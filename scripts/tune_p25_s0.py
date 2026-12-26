"""Run the approved Sprint 3 P25/seed-0 tuning pilot.

This script uses only train/validation partitions.  It never requests the test
partition and does not run final test evaluation.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from forget_me.unlearning.methods import train_unlearned
from forget_me.unlearning.selection import Candidate, select_finetuning, select_shared_pair
from forget_me.unlearning.tuning import evaluate_checkpoint_with_splits, make_candidate
from forget_me.utils.hashing import canonical_json_bytes, sha256_file, sha256_text
from forget_me.utils.reproducibility import configure_determinism

LR_GRID = (1e-3, 3e-3, 1e-2)
EPOCHS = 10
CHECKPOINT_EPOCHS = {1, 3, 5, 10}
METHODS = ("fine_tuning", "rl", "salun")
RETENTION_GUARD = 0.05


def git_info() -> dict[str, str]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], text=True).strip()

    return {
        "branch": run("branch", "--show-current"),
        "head": run("rev-parse", "HEAD"),
        "status": run("status", "--porcelain"),
    }


def target_index_for(public_id: str, name_map: dict[str, Any]) -> int:
    entry = name_map[public_id]
    index = int(entry["class_index"])
    if not 0 <= index < 62:
        raise ValueError(f"{public_id} has invalid class index {index}")
    return index


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def run_method(
    *,
    method: str,
    lr: float,
    original_state: dict[str, torch.Tensor],
    splits: dict[str, Any],
    target_index: int,
    seed: int,
    random_labels: np.ndarray,
    original_path: Path,
    retrain_path: Path,
    root: Path,
) -> tuple[dict[int, Path], dict[str, Any]]:
    run_name = f"{method}_lr{lr:g}_ep{EPOCHS}"
    run_dir = root / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "method": method,
        "target_public_id": f"P{target_index:02d}",
        "seed": seed,
        "lr": lr,
        "epochs": EPOCHS,
        "checkpoint_epochs": sorted(CHECKPOINT_EPOCHS),
        "batch_size": 32,
        "optimizer": "sgd",
        "momentum": 0.9,
        "weight_decay": 0.0,
        "source_original": str(original_path),
        "source_retrain": str(retrain_path),
        "random_labels": "random_labels.json" if method != "fine_tuning" else None,
        "test_access": "forbidden",
    }
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    checkpoints = train_unlearned(
        method=method,
        original_state=original_state,
        splits=splits,
        target_index=target_index,
        seed=seed,
        lr=lr,
        epochs=EPOCHS,
        checkpoint_epochs=CHECKPOINT_EPOCHS,
        out_dir=run_dir / "checkpoints",
        random_labels=random_labels if method != "fine_tuning" else None,
        device="cuda",
    )
    checkpoint_by_epoch = {int(path.stem.split("_")[1]): path for path in checkpoints}

    return checkpoint_by_epoch, {
        "run_name": run_name,
        "run_dir": str(run_dir),
        "config_path": str(config_path),
        "checkpoints": {str(epoch): str(path) for epoch, path in checkpoint_by_epoch.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="P25", choices=["P25"])
    parser.add_argument("--seed", type=int, default=0, choices=[0])
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--retrain", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("artifacts/tuning/p25_s0"))
    parser.add_argument(
        "--name-map",
        type=Path,
        default=Path("data/splits/name_map.json"),
    )
    args = parser.parse_args()

    import forget_me.unlearning.data as tuning_data

    if not torch.cuda.is_available():
        raise RuntimeError("P25 tuning requires CUDA")
    configure_determinism(args.seed, mode="strict")
    splits = tuning_data.load_tuning_splits()
    name_map = yaml.safe_load(args.name_map.read_text(encoding="utf-8"))
    target_index = target_index_for(args.target, name_map)
    if target_index != 25:
        raise ValueError("P25 must map to class index 25")
    root = args.out
    root.mkdir(parents=True, exist_ok=False)

    original_state = torch.load(args.original, map_location="cpu", weights_only=True)
    torch.load(args.retrain, map_location="cpu", weights_only=True)

    original_eval = evaluate_checkpoint_with_splits(
        args.original,
        splits,
        target_index=target_index,
        retrain=False,
        device="cuda",
    )
    retrain_eval = evaluate_checkpoint_with_splits(
        args.retrain,
        splits,
        target_index=target_index,
        retrain=True,
        device="cuda",
    )
    original_reference = {
        "macro_f1": original_eval["macro_f1"],
        "reject_rate": original_eval["reject_rate"],
        "target_rate": original_eval["target_rate"],
        "threshold": original_eval["threshold"],
    }
    retrain_reference = {
        "macro_f1": retrain_eval["macro_f1"],
        "reject_rate": retrain_eval["reject_rate"],
        "target_rate": retrain_eval["target_rate"],
        "threshold": retrain_eval["threshold"],
    }
    write_json(
        root / "reference.json",
        {
            "original": original_reference,
            "retrain": retrain_reference,
            "original_checkpoint": str(args.original),
            "retrain_checkpoint": str(args.retrain),
            "target_public_id": args.target,
            "target_index": target_index,
            "seed": args.seed,
        },
    )

    forget = tuning_data.build_tuning_loaders(splits, target_index).forget_train.dataset
    labels_path = root / "random_labels.json"
    # Bind the ordered vector to the split without storing names or image paths.
    paths = [sample["path"] for sample in forget.samples]
    write_json(labels_path, {
        "target_public_id": args.target,
        "seed": args.seed,
        "sample_order_sha256": sha256_text(canonical_json_bytes(paths).decode("utf-8")),
        "labels": tuning_data.make_random_labels(len(paths), target_index, args.seed).tolist(),
    })
    random_labels = np.asarray(json.loads(labels_path.read_text(encoding="utf-8"))["labels"])
    candidates: list[Candidate] = []
    run_records: list[dict[str, Any]] = []
    for method in METHODS:
        for lr in LR_GRID:
            by_epoch, record = run_method(
                method=method,
                lr=lr,
                original_state=original_state,
                splits=splits,
                target_index=target_index,
                seed=args.seed,
                random_labels=random_labels,
                original_path=args.original,
                retrain_path=args.retrain,
                root=root,
            )
            run_records.append(record)
            for epoch in sorted(CHECKPOINT_EPOCHS):
                checkpoint = by_epoch[epoch]
                metrics = evaluate_checkpoint_with_splits(
                    checkpoint,
                    splits,
                    target_index=target_index,
                    retrain=False,
                    retrain_f_predictions=retrain_eval["f_predictions"],
                    device="cuda",
                )
                candidate = make_candidate(
                    method=method,
                    lr=lr,
                    epoch=epoch,
                    checkpoint_path=checkpoint,
                    metrics=metrics,
                    retrain_reference=retrain_reference,
                    original_reference=original_reference,
                )
                candidates.append(candidate)
                write_json(
                    root / "runs" / record["run_name"] / f"candidate_{epoch:02d}.json",
                    candidate_record(candidate),
                )

    fine_tuning = select_finetuning(
        [candidate for candidate in candidates if candidate.method == "fine_tuning"]
    )
    shared = select_shared_pair(
        [candidate for candidate in candidates if candidate.method == "rl"],
        [candidate for candidate in candidates if candidate.method == "salun"],
    )
    selection = {
        "target_public_id": args.target,
        "seed": args.seed,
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
    write_json(root / "selection.json", selection)
    (root / "candidates.jsonl").write_text(
        "\n".join(
            json.dumps(candidate_record(candidate), sort_keys=True)
            for candidate in candidates
        )
        + "\n",
        encoding="utf-8",
    )
    write_json(
        root / "run_manifest.json",
        {
            "git": git_info(),
            "target_public_id": args.target,
            "target_index": target_index,
            "seed": args.seed,
            "lr_grid": list(LR_GRID),
            "epochs": EPOCHS,
            "checkpoint_epochs": sorted(CHECKPOINT_EPOCHS),
            "methods": list(METHODS),
            "runs": run_records,
            "random_labels_sha256": sha256_file(labels_path),
            "original_sha256": sha256_file(args.original),
            "retrain_sha256": sha256_file(args.retrain),
            "test_access": "forbidden",
            "final_test_evaluation": "not run",
        },
    )
    print(json.dumps(selection, indent=2, default=str))


if __name__ == "__main__":
    main()
