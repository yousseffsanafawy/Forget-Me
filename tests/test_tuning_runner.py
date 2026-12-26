"""P25 tuning CLI checks with synthetic metadata and stubbed model operations."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from forget_me.unlearning import data
from forget_me.utils.hashing import sha256_file


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import tune_p25_s0 as cli

    samples = [
        {"path": f"private/{i}.jpg", "class_index": 25, "partition": "train"} for i in range(4)
    ]
    samples.append({"path": "retain.jpg", "class_index": 0, "partition": "train"})
    monkeypatch.setattr(data, "load_tuning_splits", lambda: {"samples": samples})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("original", "retrain"):
        torch.save({}, tmp_path / name)
    mapping = {"P25": {"class_index": 25}, "P26": {"class_index": 26}}
    (tmp_path / "map").write_text(json.dumps(mapping), encoding="utf-8")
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
        },
    )
    return cli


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
        return [kwargs["out_dir"] / f"epoch_{n:02d}.pt" for n in kwargs["checkpoint_epochs"]]

    monkeypatch.setattr(runner, "train_unlearned", train)
    runner.main()
    records = list(root.glob("runs/*/candidate*.json"))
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
        config = yaml.safe_load(Path(run["config_path"]).read_text())
        assert (config["target_public_id"], config["seed"]) == ("P25", 0)
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    with pytest.raises(FileExistsError):
        runner.main()
    assert before == {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
