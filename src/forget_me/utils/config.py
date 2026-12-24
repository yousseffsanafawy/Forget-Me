"""Forget Me — shared utility helpers.

All paths here are derived from an explicit root, never from CWD, so runs are reproducible
from any working directory. Absolute machine-specific paths are never written into tracked files.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def config_hash(path: str | os.PathLike[str]) -> str:
    """SHA-256 of a config file's bytes, truncated to 8 hex characters for run folder names."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def hash_file(path: str | os.PathLike[str]) -> str:
    """Full SHA-256 hex digest of a file (used for checkpoints and splits.json)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml(path: str | os.PathLike[str]) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def dump_yaml(path: str | os.PathLike[str], data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)


@dataclass(frozen=True)
class Paths:
    """Project-relative paths. `data/raw` and `artifacts` are git-ignored on purpose."""

    root: Path = PROJECT_ROOT
    configs: Path = PROJECT_ROOT / "configs"
    data: Path = PROJECT_ROOT / "data"
    raw: Path = PROJECT_ROOT / "data" / "raw"
    manifests: Path = PROJECT_ROOT / "data" / "manifests"
    splits: Path = PROJECT_ROOT / "data" / "splits"
    src: Path = PROJECT_ROOT / "src"
    scripts: Path = PROJECT_ROOT / "scripts"
    tests: Path = PROJECT_ROOT / "tests"
    artifacts: Path = PROJECT_ROOT / "artifacts"
    checkpoints: Path = PROJECT_ROOT / "artifacts" / "checkpoints"
    runs: Path = PROJECT_ROOT / "artifacts" / "runs"
    plots: Path = PROJECT_ROOT / "artifacts" / "plots"
    reports: Path = PROJECT_ROOT / "artifacts" / "reports"
    docs: Path = PROJECT_ROOT / "docs"

    def __post_init__(self) -> None:
        for d in (
            self.configs,
            self.data,
            self.manifests,
            self.splits,
            self.scripts,
            self.tests,
            self.checkpoints,
            self.runs,
            self.plots,
            self.reports,
            self.docs,
        ):
            Path(d).mkdir(parents=True, exist_ok=True)


PATHS = Paths()
