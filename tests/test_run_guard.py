"""Tests for the non-empty run-directory guard."""

from pathlib import Path

import pytest

from forget_me.training.train import _prepare_run_dir


def test_allows_new_and_empty_run_dirs(tmp_path: Path) -> None:
    fresh = tmp_path / "fresh"
    _prepare_run_dir(fresh)
    assert fresh.is_dir()

    empty = tmp_path / "empty"
    empty.mkdir()
    _prepare_run_dir(empty)
    assert empty.is_dir()


def test_refuses_non_empty_run_dir_and_preserves_contents(tmp_path: Path) -> None:
    used = tmp_path / "used"
    used.mkdir()
    marker = used / "model.pt"
    marker.write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-empty"):
        _prepare_run_dir(used)

    assert marker.read_text(encoding="utf-8") == "do not overwrite"