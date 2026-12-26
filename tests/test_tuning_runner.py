"""P25 tuning CLI checks with synthetic metadata and stubbed model operations."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from forget_me import runtime_dependencies
from forget_me.colab_tuning import build_runner_command, load_validation_summary
from forget_me.unlearning import data, methods
from forget_me.utils.config import Paths
from forget_me.utils.hashing import sha256_file

REVISION = "a" * 40


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import tune_p25_s0 as cli

    samples = [
        {"path": f"private/{i}.jpg", "class_index": 25, "partition": "train"} for i in range(4)
    ]
    samples.append({"path": "retain.jpg", "class_index": 0, "partition": "train"})
    splits = {"samples": samples, "classes": [{"public_id": "P25", "class_index": 25}]}
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps(splits), encoding="utf-8")
    (tmp_path / "splits.json.sha256").write_text(sha256_file(split_path), encoding="utf-8")
    monkeypatch.setattr(cli, "PATHS", Paths(splits=tmp_path))
    monkeypatch.setattr(
        cli,
        "git_info",
        lambda: {
            "branch": "synthetic",
            "head": REVISION,
            "status": "",
        },
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "synthetic GPU")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (0, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: torch.get_rng_state())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device: None)
    for name in ("original", "retrain"):
        torch.save({}, tmp_path / name)
    mapping = {"P25": {"class_index": 25}, "P26": {"class_index": 26}}
    (tmp_path / "map").write_text(json.dumps(mapping), encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "TRUSTED",
        {
            "name_map": sha256_file(tmp_path / "map"),
            "original": sha256_file(tmp_path / "original"),
            "retrain": sha256_file(tmp_path / "retrain"),
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tune_p25_s0.py",
            "--original",
            str(tmp_path / "original"),
            "--retrain",
            str(tmp_path / "retrain"),
            "--name-map",
            str(tmp_path / "map"),
            "--out",
            str(tmp_path / "out"),
            "--persist-root",
            str(tmp_path / "persistent"),
            "--mode",
            "official",
            "--expected-commit",
            REVISION,
        ],
    )
    monkeypatch.setattr(
        cli,
        "evaluate_checkpoint_with_splits",
        lambda *a, **kw: {
            "macro_f1": 0.8,
            "target_rate": 0.1,
            "reject_rate": 0.2,
            "other_share": 0.7,
            "threshold": 0.5,
            "median_max_confidence_r": 0.7,
            "f_predictions": np.array([26]),
            "agreement": 1.0 if kw.get("retrain_f_predictions") is not None else None,
        },
    )
    return cli


def simulate(**kwargs):
    """Publish tiny fixture bytes at the same boundaries as the real trainer."""
    paths = []
    out = kwargs["out_dir"]
    out.mkdir(parents=True)
    for epoch in kwargs["checkpoint_epochs"]:
        path = out / f"epoch_{epoch:02d}.pt"
        path.write_bytes(f"{kwargs['method']}:{kwargs['lr']}:{epoch}".encode())
        mask = 0.25 if kwargs["method"] == "salun" else 0.0
        kwargs["on_checkpoint"](
            epoch,
            path,
            {
                "mask_seconds": mask,
                "update_seconds": epoch,
                "compute_seconds": epoch + mask,
            },
        )
        paths.append(path)
    return paths


@pytest.mark.parametrize("args", [["--target", "P26"], ["--seed", "1"]])
def test_pilot_rejects_other_settings(runner, monkeypatch, tmp_path, args):
    monkeypatch.setattr(sys, "argv", sys.argv + args)
    monkeypatch.setattr(runner, "train_unlearned", lambda **kw: pytest.fail("unexpected run"))
    with pytest.raises(SystemExit, match="2"):
        runner.main()
    assert not (tmp_path / "out").exists()


def test_cpu_rejected_before_output(runner, monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(runner, "train_unlearned", lambda **kw: pytest.fail("unexpected run"))
    with pytest.raises(RuntimeError, match="CUDA"):
        runner.main()
    assert not (tmp_path / "out").exists()


def test_wrong_target_mapping_rejected(runner, tmp_path):
    (tmp_path / "map").write_text('{"P25": {"class_index": 26}}', encoding="utf-8")
    runner.TRUSTED["name_map"] = sha256_file(tmp_path / "map")
    with pytest.raises(ValueError, match="class index 25"):
        runner.main()
    assert not (tmp_path / "out").exists()


def test_pilot_outputs(runner, monkeypatch, tmp_path):
    root = tmp_path / "out"
    labels = []

    def train(**kwargs):
        assert kwargs["device"] == "cuda"
        if kwargs["method"] != "fine_tuning":
            labels.append(kwargs["random_labels"].copy())
        return simulate(**kwargs)

    monkeypatch.setattr(runner, "train_unlearned", train)
    runner.main()
    records = list(root.glob("runs/*/attempt_*/candidate*.json"))
    assert len(records) == 36
    assert (
        len(
            {
                (row["method"], row["lr"], row["epoch"])
                for row in (json.loads(path.read_text()) for path in records)
            }
        )
        == 36
    )
    saved = root / "random_labels.json"
    payload = json.loads(saved.read_text())
    assert "private" not in saved.read_text()
    assert payload["labels"] == data.make_random_labels(4, 25, 0).tolist()
    assert len(labels) == 6
    for array in labels:
        np.testing.assert_array_equal(array, payload["labels"])
    manifest = json.loads((root / "run_manifest.json").read_text())
    assert len(manifest["runs"]) == 9
    assert len((root / "candidates.jsonl").read_text().splitlines()) == 36
    assert manifest["random_labels_sha256"] == sha256_file(saved)
    for run in manifest["runs"]:
        config = yaml.safe_load((root / run["config_path"]).read_text())
        assert (config["target_public_id"], config["seed"]) == ("P25", 0)
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    with pytest.raises(FileExistsError):
        runner.main()
    assert before == {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def resume(monkeypatch, tmp_path, name="resumed"):
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--out", str(tmp_path / name), "--resume"])


def read_manifest(root):
    return json.loads((root / "run_manifest.json").read_bytes())


def test_smoke_isolated_and_verified(runner, monkeypatch, tmp_path):
    root = tmp_path / "persistent"
    root.mkdir()  # The notebook's writable-directory probe has finished.
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--mode", "smoke"])
    monkeypatch.setattr(runner, "train_unlearned", simulate)
    monkeypatch.setattr(runner, "selection_for", lambda *a: pytest.fail("smoke selected"))
    runner.main()
    manifest = read_manifest(root)
    assert manifest["mode"] == "smoke" and manifest["status"] == "complete"
    assert manifest["candidate_count"] == len(manifest["runs"]) == 3
    assert manifest["epochs"] == 1 and manifest["checkpoint_epochs"] == [1]
    assert manifest["lr_grid"] == [0.001]
    assert not (root / "selection.json").exists()
    assert len(list(root.rglob("*.pt"))) == 3
    assert len(list(root.rglob("candidate_*.json"))) == 3
    assert len((root / "candidates.jsonl").read_text().splitlines()) == 3
    for run in manifest["runs"]:
        assert run["status"] == "complete"
        record = run["records"]["1"]
        assert record["checkpoint_sha256"] == sha256_file(root / run["checkpoints"]["1"])
        assert record["candidate_sha256"] == sha256_file(root / record["candidate_path"])
        assert run["timing"]["compute_seconds"] == 1 + run["timing"]["mask_seconds"]
        assert run["timing"]["mask_seconds"] == (0.25 if "salun" in run["run_name"] else 0)
    for path in root.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (tmp_path / "out" / path.relative_to(root)).read_bytes()
            assert str(tmp_path).encode() not in path.read_bytes()
    resume(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--mode", "official"])
    with pytest.raises(ValueError, match="Incompatible session"):
        runner.main()


def test_interruption_and_fresh_resume(runner, monkeypatch, tmp_path):
    root = tmp_path / "persistent"
    calls = []

    def interrupt(**kwargs):
        calls.append((kwargs["method"], kwargs["lr"]))
        if len(calls) == 2:
            callback = kwargs["on_checkpoint"]

            def stop(epoch, path, timing):
                callback(epoch, path, timing)
                saved = root / path.relative_to(tmp_path / "out")
                assert saved.read_bytes() == path.read_bytes()
                assert (saved.parent.parent / "candidate_01.json").is_file()
                raise KeyboardInterrupt

            kwargs["on_checkpoint"] = stop
        return simulate(**kwargs)

    monkeypatch.setattr(runner, "train_unlearned", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.main()
    manifest = read_manifest(root)
    assert manifest["status"] == "interrupted"
    assert [a["status"] for a in manifest["attempts"]] == ["complete", "failed"]
    assert manifest["candidate_count"] == 4
    assert not (root / "selection.json").exists()
    previous = {p: p.read_bytes() for p in (root / "runs").rglob("*") if p.is_file()}
    resume(monkeypatch, tmp_path)
    runner.main()
    assert calls.count(("fine_tuning", 0.001)) == 1
    assert calls.count(("fine_tuning", 0.003)) == 2
    assert len(calls) == 10
    assert all(path.read_bytes() == value for path, value in previous.items())
    manifest = read_manifest(root)
    assert manifest["status"] == "complete"
    assert len(manifest["runs"]) == 9 and len(manifest["attempts"]) == 10
    assert manifest["runs"][1]["attempt"] == 2
    candidates = [
        json.loads(line) for line in (root / "candidates.jsonl").read_bytes().splitlines()
    ]
    assert len(candidates) == len({c["checkpoint_path"] for c in candidates}) == 36
    assert len(list(root.rglob("*.pt"))) == 37
    assert json.loads((root / "selection.json").read_bytes())["candidate_count"] == 36
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    resume(monkeypatch, tmp_path, "again")
    runner.main()
    assert len(calls) == 10
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "pattern",
    [
        "runs/*/*/checkpoints/*.pt",
        "runs/*/*/candidate_*.json",
        "runs/*/*/config.yaml",
        "random_labels.json",
        "reference.json",
        "candidates.jsonl",
        "run_manifest.json",
    ],
)
def test_corrupt_resume_fails_before_training(runner, monkeypatch, tmp_path, pattern):
    root = tmp_path / "persistent"
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--mode", "smoke"])
    monkeypatch.setattr(runner, "train_unlearned", simulate)
    runner.main()
    path = next(root.glob(pattern))
    path.write_bytes(path.read_bytes() + b"corruption")
    resume(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "train_unlearned", lambda **kw: pytest.fail("unexpected run"))
    with pytest.raises(ValueError):
        runner.main()


@pytest.mark.parametrize("file", ["original", "retrain", "map", "splits.json"])
def test_input_hash_guard_before_model_load(runner, monkeypatch, tmp_path, file):
    (tmp_path / file).write_bytes(b"modified")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unexpected model load"))
    with pytest.raises(ValueError, match="corrupt"):
        runner.main()
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("head, status", [(REVISION, " M dirty"), ("b" * 40, ""), ("a" * 7, "")])
def test_expected_clean_revision(runner, monkeypatch, tmp_path, head, status):
    monkeypatch.setattr(runner, "git_info", lambda: {"head": head, "status": status})
    with pytest.raises(RuntimeError, match="clean checkout"):
        runner.main()
    assert not (tmp_path / "out").exists()


def test_determinism_preflight(runner, monkeypatch, tmp_path):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)

    def initialized():
        assert runner.os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        return True

    monkeypatch.setattr(torch.cuda, "is_initialized", initialized)
    with pytest.raises(RuntimeError, match="initialized"):
        runner.main()
    assert not (tmp_path / "out").exists()


def test_session_collision_and_environment_mismatch(runner, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--mode", "smoke"])
    monkeypatch.setattr(runner, "train_unlearned", simulate)
    runner.main()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--out", str(tmp_path / "other")])
    with pytest.raises(FileExistsError):
        runner.main()
    resume(monkeypatch, tmp_path, "out")
    with pytest.raises(FileExistsError):
        runner.main()
    resume(monkeypatch, tmp_path)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "different GPU")
    with pytest.raises(ValueError, match="Incompatible session"):
        runner.main()


def test_copy_error_prevents_completion(runner, monkeypatch, tmp_path):
    from forget_me.unlearning import persistence

    write = persistence._write

    def corrupt(destination, source, **kwargs):
        digest = write(destination, source, **kwargs)
        if destination.suffix == ".pt":
            destination.write_bytes(b"damaged")
            return sha256_file(destination)
        return digest

    monkeypatch.setattr(persistence, "_write", corrupt)
    monkeypatch.setattr(runner, "train_unlearned", simulate)
    with pytest.raises(ValueError, match="checksum mismatch"):
        runner.main()
    manifest = read_manifest(tmp_path / "persistent")
    assert not manifest["runs"]
    assert manifest["attempts"][0]["status"] == "failed"
    resume(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="corrupt"):
        runner.main()


def test_timing_excludes_io_and_callback(monkeypatch, tmp_path):
    """Only the synthetic compute windows advance the synchronized clock."""
    from types import SimpleNamespace

    clock = [0.0]
    syncs = []

    def tick(device):
        syncs.append(device)
        clock[0] += 1
        return clock[0]

    monkeypatch.setattr(methods, "_sync_time", tick)
    monkeypatch.setattr(methods, "build_model", lambda *a, **kw: torch.nn.Linear(2, 62))
    monkeypatch.setattr(methods, "_masked_step", lambda *a, **kw: None)
    samples = [(torch.ones(2), 25, "a"), (torch.ones(2), 25, "b")]
    batch = (torch.ones(2, 2), torch.tensor([7, 7]), ["c", "d"])
    loaders = SimpleNamespace(
        forget_train=SimpleNamespace(dataset=samples, generator=torch.Generator()),
        retain_train=[batch],
        mask_train=[batch],
    )
    monkeypatch.setattr(methods, "build_tuning_loaders", lambda *a, **kw: loaders)
    model = torch.nn.Linear(2, 62)
    events = []

    def checkpoint(epoch, path, timing):
        assert path.is_file()
        events.append((epoch, timing))
        clock[0] += 1000  # Simulate expensive checkpoint and validation work.

    methods.train_unlearned(
        method="salun",
        original_state=model.state_dict(),
        splits={},
        target_index=25,
        seed=0,
        lr=0.001,
        epochs=2,
        checkpoint_epochs=[1, 2],
        batch_size=2,
        device="cpu",
        out_dir=tmp_path,
        on_checkpoint=checkpoint,
    )
    assert len(syncs) == 12
    assert [epoch for epoch, _ in events] == [1, 2]
    for epoch, timing in events:
        assert timing == {
            "mask_seconds": 2,
            "update_seconds": 2 * epoch,
            "compute_seconds": 2 + 2 * epoch,
        }


def test_cuda_clock_synchronizes_before_reading(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(device))
    monkeypatch.setattr(methods, "perf_counter", lambda: calls.append("clock"))
    methods._sync_time("cuda")
    assert calls == ["cuda", "clock"]


def test_checkpoint_saved_before_validation_and_rng_restored(runner, monkeypatch, tmp_path):
    root = tmp_path / "persistent"
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--mode", "smoke"])
    evaluate = runner.evaluate_checkpoint_with_splits

    def validate(path, *args, **kwargs):
        if path.suffix == ".pt":
            saved = root / path.relative_to(tmp_path / "out")
            assert saved.read_bytes() == path.read_bytes()
            assert read_manifest(root)["attempts"][0]["records"]["1"]["checkpoint_sha256"]
            raise ConnectionError("synthetic disconnect")
        return evaluate(path, *args, **kwargs)

    monkeypatch.setattr(runner, "evaluate_checkpoint_with_splits", validate)
    monkeypatch.setattr(runner, "train_unlearned", simulate)
    with pytest.raises(ConnectionError):
        runner.main()
    assert not list(root.rglob("candidate_*.json"))
    assert len(list(root.rglob("*.pt"))) == 1
    resume(monkeypatch, tmp_path)

    def noisy_evaluation(*args, **kwargs):
        torch.rand(100)
        return evaluate(*args, **kwargs)

    def check_rng(**kwargs):
        before = torch.get_rng_state()
        paths = simulate(**kwargs)
        assert torch.equal(before, torch.get_rng_state())
        return paths

    monkeypatch.setattr(runner, "evaluate_checkpoint_with_splits", noisy_evaluation)
    monkeypatch.setattr(runner, "train_unlearned", check_rng)
    runner.main()
    manifest = read_manifest(root)
    assert manifest["runs"][0]["attempt"] == 2
    assert manifest["candidate_count"] == 3


@pytest.mark.parametrize("mismatch", ["revision", "configuration", "ordering", "labels"])
def test_resume_rejects_changed_provenance(runner, monkeypatch, tmp_path, mismatch):
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--mode", "smoke"])
    monkeypatch.setattr(runner, "train_unlearned", simulate)
    runner.main()
    resume(monkeypatch, tmp_path)
    if mismatch == "revision":
        monkeypatch.setattr(runner, "git_info", lambda: {"head": "b" * 40, "status": ""})
        monkeypatch.setattr(sys, "argv", [*sys.argv, "--expected-commit", "b" * 40])
    elif mismatch == "configuration":
        monkeypatch.setattr(runner, "LR_GRID", (0.003,))
    elif mismatch == "ordering":
        load = data.load_tuning_splits

        def reordered(path):
            splits = load(path)
            splits["samples"].reverse()
            return splits

        monkeypatch.setattr(data, "load_tuning_splits", reordered)
    else:
        monkeypatch.setattr(data, "make_random_labels", lambda *a: np.array([1, 2, 3, 4]))
    with pytest.raises(ValueError, match="Incompatible"):
        runner.main()


@pytest.mark.parametrize("mode, count", [("smoke", 3), ("official", 36)])
def test_notebook_command_runs_actual_cli(runner, monkeypatch, tmp_path, mode, count):
    """Exercise the notebook builder, actual parser, session writer and reader together."""
    root = tmp_path / "persistent"
    root.mkdir()
    (tmp_path / "name_map.json").write_bytes((tmp_path / "map").read_bytes())
    monkeypatch.setattr(runner, "train_unlearned", simulate)
    arguments = {
        "python_executable": sys.executable,
        "script_path": Path(runner.__file__),
        "original_checkpoint": tmp_path / "original",
        "retrain_checkpoint": tmp_path / "retrain",
        "persist_root": root,
        "expected_commit": REVISION,
        "mode": mode,
        "confirm_smoke": mode == "smoke",
        "confirm_official": mode == "official",
    }
    command = build_runner_command(**arguments, out_dir=tmp_path / "out")
    monkeypatch.setattr(sys, "argv", command[1:])
    runner.main()
    manifest = read_manifest(root)
    summary = load_validation_summary(root)
    assert summary["mode"] == mode
    assert summary["candidate_count"] == manifest["candidate_count"] == count
    assert (root / "selection.json").exists() == (mode == "official")
    assert manifest["candidates_sha256"] == sha256_file(root / "candidates.jsonl")
    assert (
        manifest["environment"]["versions"]
        == runtime_dependencies.verify_runtime_dependencies(runner.PATHS.root / "requirements.txt")[
            "versions"
        ]
    )
    rows = [json.loads(line) for line in (root / "candidates.jsonl").read_bytes().splitlines()]
    timings = {
        path: run["records"][epoch]["timing"]
        for run in manifest["runs"]
        for epoch, path in run["checkpoints"].items()
    }
    assert len(timings) == len(rows) == count
    for row in rows:
        assert {
            "method",
            "lr",
            "epoch",
            "target_rate",
            "reject_rate",
            "other_share",
            "macro_f1",
        } <= row.keys()
        timing = timings[row["checkpoint_path"]]
        assert timing["compute_seconds"] == timing["update_seconds"] + timing["mask_seconds"]
    assert sum(event["event"] == "checkpoint_verified" for event in manifest["events"]) == count
    command = build_runner_command(**arguments, out_dir=tmp_path / "restore", resume=True)
    monkeypatch.setattr(sys, "argv", command[1:])
    monkeypatch.setattr(
        runner, "train_unlearned", lambda **kw: pytest.fail("unexpected retraining")
    )
    runner.main()
    assert (tmp_path / "restore" / "candidates.jsonl").read_bytes() == (
        root / "candidates.jsonl"
    ).read_bytes()


def test_runner_rejects_numpy_drift_before_loading_models(runner, monkeypatch, tmp_path):
    version = runtime_dependencies.metadata.version
    monkeypatch.setattr(
        runtime_dependencies.metadata,
        "version",
        lambda name: "2.4.6" if name == "numpy" else version(name),
    )
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unexpected model load"))
    with pytest.raises(RuntimeError, match="numpy"):
        runner.main()
    assert not (tmp_path / "out").exists()


def test_interrupted_aggregate_corruption_is_not_overwritten(runner, monkeypatch, tmp_path):
    root = tmp_path / "persistent"

    def disconnect(**kwargs):
        raise ConnectionError("synthetic interruption")

    monkeypatch.setattr(runner, "train_unlearned", disconnect)
    with pytest.raises(ConnectionError):
        runner.main()
    aggregate = root / "candidates.jsonl"
    aggregate.write_bytes(b"damaged")
    resume(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="corrupt"):
        runner.main()
    assert aggregate.read_bytes() == b"damaged"


def test_completed_smoke_rejects_selection_file(runner, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--mode", "smoke"])
    monkeypatch.setattr(runner, "train_unlearned", simulate)
    runner.main()
    (tmp_path / "persistent" / "selection.json").write_bytes(b"{}")
    resume(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="Unexpected selection"):
        runner.main()
