"""Wiring checks for the Colab pilot notebook."""

import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "pilot_colab.ipynb"
TARGET_COMMIT = "590b3aeb90e356e90700c95f5234bc69a55fa63e"


def _code() -> str:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "\n".join("".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code")


def test_notebook_targets_exact_commit_and_clean_detached_checkout() -> None:
    src = _code()
    assert TARGET_COMMIT in src
    assert '"checkout", "--detach", TARGET_COMMIT' in src
    assert "assert commit == TARGET_COMMIT" in src
    assert 'assert status == ""' in src
    assert "git checkout BRANCH" not in src


def test_notebook_uses_unique_run_root_and_strict_metadata() -> None:
    src = _code()
    assert "RUN_ROOT" in src
    assert "assert not RUN_ROOT.exists()" in src
    assert "cuda_initialized_at_configure" in src
    assert "warn_only" in src
    assert "RUNS =" not in src
    assert "str(RUNS)" not in src
    assert "git checkout BRANCH" not in src