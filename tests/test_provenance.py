"""Provenance capture, strict clean-checkout gate, and applied determinism flags."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from forget_me.training.train import RunConfig, execute_run
from forget_me.utils.provenance import git_provenance, require_clean
from forget_me.utils.reproducibility import deterministic_flags


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "tracked.txt").write_text("one\n", encoding="utf-8")
    _git(tmp_path, "add", "tracked.txt")
    _git(tmp_path, "commit", "-qm", "init")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_clean_provenance(repo: Path) -> None:
    prov = git_provenance()
    assert prov["clean"] is True
    assert prov["status_porcelain"] == ""
    assert len(str(prov["head"])) == 40
    assert str(prov["branch"]) in {"main", "master"}
    assert require_clean(prov) is None


def test_untracked_file_makes_dirty(repo: Path) -> None:
    (repo / "new.txt").write_text("x\n", encoding="utf-8")
    prov = git_provenance()
    assert prov["clean"] is False
    assert "?? new.txt" in prov["status_porcelain"]
    with pytest.raises(RuntimeError, match="dirty"):
        require_clean(prov)


def test_failed_status_cannot_authorize_training(repo, monkeypatch):
    original = subprocess.check_output

    def check_output(args, **kwargs):
        if args[1] == "status":
            raise subprocess.CalledProcessError(1, args)
        return original(args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", check_output)
    with pytest.raises(RuntimeError, match="dirty"):
        require_clean(git_provenance())


def test_tracked_change_makes_dirty_and_summarised(repo: Path) -> None:
    (repo / "tracked.txt").write_text("two\n", encoding="utf-8")
    prov = git_provenance()
    assert prov["clean"] is False
    assert prov["status_porcelain"].startswith(" M tracked.txt")
    assert "tracked.txt" in prov["tracked_diff"]
    with pytest.raises(RuntimeError, match="dirty"):
        require_clean(prov)


def test_require_clean_refuses_before_training(repo: Path) -> None:
    (repo / "dirty.txt").write_text("x\n", encoding="utf-8")
    cfg = RunConfig(
        method="original",
        target_public_id=None,
        require_clean=True,
        out_root=repo / "out",
    )
    with pytest.raises(RuntimeError, match="dirty"):
        execute_run(cfg)
    assert not (repo / "out").exists()


def test_deterministic_flags_are_applied(repo: Path) -> None:
    previous_deterministic = torch.backends.cudnn.deterministic
    previous_benchmark = torch.backends.cudnn.benchmark
    try:
        flags = deterministic_flags()
        assert flags["cudnn_deterministic"] is True
        assert flags["cudnn_benchmark"] is False
        assert flags["torch_use_deterministic_algorithms"] is True
        assert flags["warn_only"] is True
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False
        assert torch.are_deterministic_algorithms_enabled() is True
    finally:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = previous_deterministic
        torch.backends.cudnn.benchmark = previous_benchmark


def test_cli_exposes_require_clean() -> None:
    root = Path(__file__).resolve().parents[1]
    for script in ("scripts/train_original.py", "scripts/train_retrained.py"):
        proc = subprocess.run(
            [sys.executable, str(root / script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "--require-clean" in proc.stdout
