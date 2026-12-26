"""P25 seed-0 validation runner with isolated smoke and official sessions."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import yaml

from forget_me.runtime_dependencies import verify_runtime_dependencies
from forget_me.unlearning import data
from forget_me.unlearning.methods import train_unlearned
from forget_me.unlearning.persistence import Session, json_bytes, verify
from forget_me.unlearning.selection import Candidate, select_finetuning, select_shared_pair
from forget_me.unlearning.tuning import evaluate_checkpoint_with_splits, make_candidate
from forget_me.utils.config import PATHS
from forget_me.utils.hashing import canonical_json_bytes, sha256_file, sha256_text
from forget_me.utils.reproducibility import configure_determinism

LR_GRID = (1e-3, 3e-3, 1e-2)
EPOCHS = 10
CHECKPOINT_EPOCHS = {1, 3, 5, 10}
METHODS = ("fine_tuning", "rl", "salun")
RETENTION_GUARD = 0.05

# Approved Sprint 1 inputs from docs/PROJECT_HANDOFF.md sections 2 and 8.
TRUSTED = {
    "name_map": "c675cd938be32e19895e54c92b6d76105815b4ac9b951b2aad8044d6fd01be17",
    "original": "a5a542a0d71c063cca8c72c0bced30c75f21ced479c057bf9c4c45ea5dadce23",
    "retrain": "62dcfffa7c1d832a99d4fa249bf1a535b478a792961b881983934287ea322473",
}


def git_info() -> dict[str, str]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=PATHS.root, text=True).strip()

    return {
        "branch": run("branch", "--show-current"),
        "head": run("rev-parse", "HEAD"),
        "status": run("status", "--porcelain", "--untracked-files=all"),
    }


def runtime(seed: int, profile: str = "local") -> dict:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    pins_file = {"local": "requirements.txt", "colab-l4": "requirements-colab-l4.txt"}[profile]
    dependencies = verify_runtime_dependencies(PATHS.root / pins_file)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized before strict determinism preflight")
    if not torch.cuda.is_available():
        raise RuntimeError("P25 tuning requires CUDA")
    settings = configure_determinism(seed, mode="strict")
    if (
        settings["cuda_initialized_at_configure"]
        or not torch.are_deterministic_algorithms_enabled()
        or torch.is_deterministic_algorithms_warn_only_enabled()
        or not torch.backends.cudnn.deterministic
        or torch.backends.cudnn.benchmark
    ):
        raise RuntimeError("Strict determinism is required")
    return {
        "runtime_profile": profile,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": dependencies["versions"],
        "distribution_versions": dependencies["distribution_versions"],
        "base_versions": dependencies["base_versions"],
        "pins": dependencies["pins"],
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "determinism": settings,
    }


def verify_inputs(args: argparse.Namespace) -> tuple[dict, dict]:
    split_path = PATHS.splits / "splits.json"
    split_hash = split_path.with_suffix(".json.sha256").read_text().split()[0]
    verify(split_path, split_hash)
    verify(args.name_map, TRUSTED["name_map"])
    verify(args.original, TRUSTED["original"])
    verify(args.retrain, TRUSTED["retrain"])
    splits = data.load_tuning_splits(split_path)
    mapping = json.loads(args.name_map.read_bytes())
    ids = {row["public_id"]: row["class_index"] for row in splits["classes"]}
    if mapping["P25"]["class_index"] != 25 or ids.get("P25") != 25:
        raise ValueError("P25 must map to class index 25")
    return splits, {"split_sha256": split_hash, **{f"{k}_sha256": v for k, v in TRUSTED.items()}}


def candidate_record(candidate: Candidate) -> dict[str, Any]:
    return {
        "method": candidate.method,
        "lr": candidate.lr,
        "epoch": candidate.epoch,
        "checkpoint_path": candidate.checkpoint_path,
        "target_rate": candidate.target_rate,
        "reject_rate": candidate.reject_rate,
        "other_share": candidate.other_share,
        "macro_f1": candidate.macro_f1,
        "threshold": candidate.threshold,
        "score": candidate.score,
        "retention_drop": candidate.retention_drop,
        "passed_guard": candidate.passed_guard,
        "agreement": candidate.agreement,
        "median_max_confidence_r": candidate.median_max_confidence_r,
    }


def trial_configs(mode: str, inputs: dict) -> dict[str, dict]:
    lrs = LR_GRID if mode == "official" else LR_GRID[:1]
    epochs = EPOCHS if mode == "official" else 1
    checkpoints = sorted(CHECKPOINT_EPOCHS) if mode == "official" else [1]
    return {
        f"{method}_lr{lr:g}_ep{epochs}": {
            "mode": mode,
            "method": method,
            "target_public_id": "P25",
            "seed": 0,
            "lr": lr,
            "epochs": epochs,
            "checkpoint_epochs": checkpoints,
            "batch_size": 32,
            "num_workers": 0,
            "optimizer": "sgd",
            "momentum": 0.9,
            "weight_decay": 0.0,
            "source_original": inputs["original_sha256"],
            "source_retrain": inputs["retrain_sha256"],
            "random_labels": "random_labels.json" if method != "fine_tuning" else None,
            "test_access": "forbidden",
        }
        for method in METHODS
        for lr in lrs
    }


def labels_for(splits: dict) -> dict:
    samples = data.build_tuning_loaders(splits, 25).forget_train.dataset.samples
    paths = [sample["path"] for sample in samples]
    return {
        "target_public_id": "P25",
        "seed": 0,
        "sample_order_sha256": sha256_text(canonical_json_bytes(paths).decode()),
        "labels": data.make_random_labels(len(paths), 25, 0).tolist(),
    }


def references(args: argparse.Namespace, splits: dict, inputs: dict) -> dict:
    result = {
        "target_public_id": "P25",
        "target_index": 25,
        "seed": 0,
        "original_checkpoint": inputs["original_sha256"],
        "retrain_checkpoint": inputs["retrain_sha256"],
    }
    for name, path in (("original", args.original), ("retrain", args.retrain)):
        metrics = evaluate_checkpoint_with_splits(
            path, splits, target_index=25, retrain=name == "retrain", device="cuda"
        )
        result[name] = {
            key: metrics[key] for key in ("macro_f1", "reject_rate", "target_rate", "threshold")
        }
        if name == "retrain":
            result["retrain_f_predictions"] = metrics["f_predictions"].tolist()
    return result


def selection_for(candidates: list[Candidate]) -> dict:
    fine_tuning = select_finetuning([c for c in candidates if c.method == "fine_tuning"])
    shared = select_shared_pair(
        [c for c in candidates if c.method == "rl"],
        [c for c in candidates if c.method == "salun"],
    )
    return {
        "target_public_id": "P25",
        "seed": 0,
        "retention_guard": RETENTION_GUARD,
        "finetuning": candidate_record(fine_tuning),
        "shared_rl_salun": {
            "pair": shared["pair"],
            "rl": candidate_record(shared["rl"]),
            "salun": candidate_record(shared["salun"]),
            "eligible": shared["eligible"],
            "failed_methods": shared["failed_methods"],
        },
        "candidate_count": len(candidates),
    }


def log_event(manifest: dict, event: str, **details) -> None:
    entry = {"utc": datetime.now(UTC).isoformat(), "event": event, **details}
    manifest["events"].append(entry)
    print(json.dumps(entry), flush=True)


def restore_runs(session: Session, manifest: dict, configs: dict) -> dict[str, list[Candidate]]:
    """Check every recorded file, even those belonging to interrupted attempts."""
    completed = {}
    for attempt in manifest["attempts"]:
        name = attempt["run_name"]
        config = configs[name]
        directory = f"runs/{name}/attempt_{attempt['attempt']:04d}"
        if attempt["run_dir"] != directory or name in completed:
            raise ValueError("Duplicate or incompatible attempt")
        config_path = session.restore(f"{directory}/config.yaml", attempt["config_sha256"])
        if yaml.safe_load(config_path.read_bytes()) != config:
            raise ValueError("Incompatible trial configuration")
        records = []
        for epoch, pair in attempt["records"].items():
            number = int(epoch)
            if number not in config["checkpoint_epochs"]:
                raise ValueError("Unexpected checkpoint epoch")
            checkpoint = f"{directory}/checkpoints/epoch_{number:02d}.pt"
            if attempt["checkpoints"].get(epoch) != checkpoint:
                raise ValueError("Incompatible checkpoint path")
            session.restore(checkpoint, pair["checkpoint_sha256"])
            if "candidate_sha256" not in pair and attempt["status"] != "complete":
                continue
            candidate_path = f"{directory}/candidate_{number:02d}.json"
            if pair["candidate_path"] != candidate_path:
                raise ValueError("Incompatible validation record path")
            saved = session.restore(candidate_path, pair["candidate_sha256"])
            candidate = Candidate(**json.loads(saved.read_bytes()))
            if (candidate.method, candidate.lr, candidate.epoch, candidate.checkpoint_path) != (
                config["method"],
                config["lr"],
                number,
                checkpoint,
            ):
                raise ValueError("Incompatible validation record")
            records.append(candidate)
        if attempt["status"] == "complete":
            if sorted(c.epoch for c in records) != config["checkpoint_epochs"]:
                raise ValueError("Missing or duplicate completed epoch")
            completed[name] = sorted(records, key=lambda c: c.epoch)
        elif attempt["status"] == "running":
            attempt["status"] = "interrupted"
            log_event(manifest, "trial_interrupted", run=name, attempt=attempt["attempt"])
    return completed


def aggregate(session: Session, manifest: dict, completed: dict[str, list[Candidate]]) -> None:
    candidates = [c for records in completed.values() for c in records]
    lines = b"".join(canonical_json_bytes(candidate_record(c)) + b"\n" for c in candidates)
    path = session.persistent / "candidates.jsonl"
    if path.exists():
        # A disconnect can publish the next aggregate before its manifest update.
        if path.read_bytes() != lines:
            verify(path, manifest["candidates_sha256"])
    manifest["candidate_count"] = len(candidates)
    manifest["candidates_sha256"] = session.save("candidates.jsonl", lines, replace=True)
    manifest["runs"] = [
        attempt for attempt in manifest["attempts"] if attempt["status"] == "complete"
    ]


def run_method(
    session: Session,
    manifest: dict,
    name: str,
    config: dict,
    original_state: dict,
    splits: dict,
    labels: np.ndarray,
    reference: dict,
) -> list[Candidate]:
    """Commit a trial only after every checkpoint and validation record verifies."""
    number = 1 + sum(a["run_name"] == name for a in manifest["attempts"])
    directory = f"runs/{name}/attempt_{number:04d}"
    # An interruption can leave a reserved directory before the first manifest update.
    while (session.persistent / directory).exists():
        number += 1
        directory = f"runs/{name}/attempt_{number:04d}"
    (session.persistent / directory).mkdir(parents=True)
    config_path = f"{directory}/config.yaml"
    attempt = {
        "run_name": name,
        "attempt": number,
        "run_dir": directory,
        "status": "running",
        "config_path": config_path,
        "config_sha256": session.save(config_path, yaml.safe_dump(config).encode()),
        "records": {},
        "checkpoints": {},
    }
    manifest["attempts"].append(attempt)
    log_event(manifest, "trial_started", run=name, attempt=number)
    session.save_manifest(manifest)
    candidates = []

    def checkpoint(epoch: int, path: Path, timing: dict) -> None:
        relative = f"{directory}/checkpoints/epoch_{epoch:02d}.pt"
        if (
            path != session.local / relative
            or epoch not in config["checkpoint_epochs"]
            or str(epoch) in attempt["records"]
        ):
            raise ValueError("Unexpected or duplicate checkpoint")
        started = perf_counter()
        digest = sha256_file(path)
        attempt["checkpoints"][str(epoch)] = relative
        pair = {"checkpoint_sha256": digest, "timing": timing}
        attempt["records"][str(epoch)] = pair
        attempt["timing"] = timing
        session.publish(relative, digest)
        persistence_seconds = perf_counter() - started
        log_event(manifest, "checkpoint_saved", run=name, attempt=number, epoch=epoch)
        session.save_manifest(manifest)
        # Evaluation constructs a model and iterates loaders. Preserve the training RNGs.
        started = perf_counter()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            metrics = evaluate_checkpoint_with_splits(
                path,
                splits,
                target_index=25,
                device="cuda",
                retrain_f_predictions=np.asarray(reference["retrain_f_predictions"]),
            )
        validation_seconds = perf_counter() - started
        candidate = make_candidate(
            method=config["method"],
            lr=config["lr"],
            epoch=epoch,
            checkpoint_path=relative,
            metrics=metrics,
            original_reference=reference["original"],
            retrain_reference=reference["retrain"],
        )
        candidate_path = f"{directory}/candidate_{epoch:02d}.json"
        started = perf_counter()
        candidate_hash = session.save(candidate_path, json_bytes(candidate_record(candidate)))
        persistence_seconds += perf_counter() - started
        pair.update(
            {
                "candidate_sha256": candidate_hash,
                "candidate_path": candidate_path,
                "validation_seconds": validation_seconds,
                "persistence_seconds": persistence_seconds,
            }
        )
        candidates.append(candidate)
        log_event(
            manifest,
            "checkpoint_verified",
            run=name,
            attempt=number,
            epoch=epoch,
            timing=timing,
            validation_seconds=validation_seconds,
            persistence_seconds=persistence_seconds,
        )
        session.save_manifest(manifest)

    try:
        train_unlearned(
            method=config["method"],
            original_state=original_state,
            splits=splits,
            target_index=25,
            seed=0,
            lr=config["lr"],
            epochs=config["epochs"],
            checkpoint_epochs=config["checkpoint_epochs"],
            out_dir=session.local / directory / "checkpoints",
            random_labels=labels if config["random_labels"] else None,
            device="cuda",
            on_checkpoint=checkpoint,
        )
        if [c.epoch for c in candidates] != config["checkpoint_epochs"]:
            raise ValueError("Incomplete trial")
        verify(session.persistent / config_path, attempt["config_sha256"])
        for epoch, pair in attempt["records"].items():
            verify(session.persistent / attempt["checkpoints"][epoch], pair["checkpoint_sha256"])
            verify(session.persistent / pair["candidate_path"], pair["candidate_sha256"])
    except BaseException as error:
        attempt["status"] = "failed"
        manifest["status"] = "interrupted"
        log_event(manifest, "trial_failed", run=name, attempt=number, error=type(error).__name__)
        session.save_manifest(manifest)
        raise

    attempt["status"] = "complete"
    log_event(manifest, "trial_complete", run=name, attempt=number, timing=attempt["timing"])
    session.save_manifest(manifest)
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="P25", choices=["P25"])
    parser.add_argument("--seed", type=int, default=0, choices=[0])
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--retrain", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name-map", type=Path, default=PATHS.splits / "name_map.json")
    parser.add_argument("--mode", required=True, choices=["smoke", "official"])
    parser.add_argument("--persist-root", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--runtime-profile", choices=["local", "colab-l4"], default="local")
    args = parser.parse_args()

    started = perf_counter()
    git = git_info()
    if git["status"] or len(args.expected_commit) != 40 or git["head"] != args.expected_commit:
        raise RuntimeError("A clean checkout at the expected full Git revision is required")
    environment = runtime(args.seed, args.runtime_profile)
    splits, inputs = verify_inputs(args)
    configs = trial_configs(args.mode, inputs)
    labels = labels_for(splits)
    identity = {
        "mode": args.mode,
        "commit_sha": git["head"],
        "environment": environment,
        "target_public_id": args.target,
        "target_index": 25,
        "seed": args.seed,
        "methods": list(METHODS),
        "lr_grid": sorted({c["lr"] for c in configs.values()}),
        "epochs": next(iter(configs.values()))["epochs"],
        "checkpoint_epochs": next(iter(configs.values()))["checkpoint_epochs"],
        "retention_guard": RETENTION_GUARD,
        "configs": configs,
        "sample_order_sha256": labels["sample_order_sha256"],
        "test_access": "forbidden",
        "final_test_evaluation": "not run",
        **inputs,
    }
    session = Session(args.out, args.persist_root, resume=args.resume)
    completed = {}
    if args.resume:
        manifest = session.load_manifest()
        if any(manifest.get(k) != v for k, v in identity.items()):
            raise ValueError("Incompatible session, inputs, environment or configuration")
        label_path = session.restore("random_labels.json", manifest["random_labels_sha256"])
        if json.loads(label_path.read_bytes()) != labels:
            raise ValueError("Incompatible shared labels or sample order")
        completed = restore_runs(session, manifest, configs)
    else:
        manifest = {
            **identity,
            "git": git,
            "status": "preparing",
            "attempts": [],
            "runs": [],
            "events": [],
            "candidate_count": 0,
        }
        manifest["random_labels_sha256"] = session.save("random_labels.json", json_bytes(labels))
        session.save_manifest(manifest)

    labels = np.asarray(json.loads((session.local / "random_labels.json").read_bytes())["labels"])
    if "reference_sha256" in manifest:
        path = session.restore("reference.json", manifest["reference_sha256"])
        reference = json.loads(path.read_bytes())
    else:
        reference = references(args, splits, inputs)
        reference_path = session.persistent / "reference.json"
        if reference_path.exists():
            if reference_path.read_bytes() != json_bytes(reference):
                raise ValueError("Incompatible reference")
            manifest["reference_sha256"] = sha256_file(reference_path)
            session.restore("reference.json", manifest["reference_sha256"])
        else:
            manifest["reference_sha256"] = session.save("reference.json", json_bytes(reference))

    selection_path = session.persistent / "selection.json"
    if selection_path.exists() and (args.mode == "smoke" or set(completed) != set(configs)):
        raise ValueError("Unexpected selection for this session")
    if manifest["status"] == "complete":
        if set(completed) != set(configs):
            raise ValueError("Incomplete session marked complete")
        session.restore("candidates.jsonl", manifest["candidates_sha256"])
        if args.mode == "official":
            session.restore("selection.json", manifest["selection_sha256"])
        session.restore("run_manifest.json", sha256_file(session.persistent / "run_manifest.json"))
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "status": "verified",
                    "candidate_count": manifest["candidate_count"],
                }
            )
        )
        return

    manifest["status"] = "running"
    log_event(
        manifest,
        "resumed" if args.resume else "prepared",
        preparation_seconds=perf_counter() - started,
        verified_trials=len(completed),
    )
    aggregate(session, manifest, completed)
    session.save_manifest(manifest)

    if set(completed) != set(configs):
        original = torch.load(args.original, map_location="cpu", weights_only=True)
        for name, config in configs.items():
            if name not in completed:
                completed[name] = run_method(
                    session, manifest, name, config, original, splits, labels, reference
                )
                aggregate(session, manifest, completed)
                session.save_manifest(manifest)

    if args.mode == "official":
        candidates = [c for records in completed.values() for c in records]
        selection = selection_for(candidates)
        selection_bytes = json_bytes(selection)
        if selection_path.exists():
            # The previous process may have stopped after publishing selection.
            if selection_path.read_bytes() != selection_bytes:
                raise ValueError("Corrupt selection")
            manifest["selection_sha256"] = sha256_file(selection_path)
            session.restore("selection.json", manifest["selection_sha256"])
        else:
            manifest["selection_sha256"] = session.save("selection.json", selection_bytes)
    manifest["status"] = "complete"
    log_event(
        manifest, "session_complete", mode=args.mode, candidate_count=manifest["candidate_count"]
    )
    session.save_manifest(manifest)


if __name__ == "__main__":
    main()
