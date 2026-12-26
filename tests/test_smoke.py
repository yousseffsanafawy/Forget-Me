"""Sprint 0 smoke checks: package imports, config loading, hashing, seeding."""

from __future__ import annotations

import torch

from forget_me.utils import PATHS, set_seed, sha256_text
from forget_me.utils.config import load_yaml
from forget_me.utils.hashing import canonical_json_bytes


def test_package_imports_and_paths_resolve() -> None:
    assert PATHS.root.is_dir()
    assert (PATHS.configs / "model" / "resnet18.yaml").is_file()
    assert (PATHS.data / "raw").name == "raw"


def test_public_hash_file_export(tmp_path):
    from forget_me.utils import hash_file, sha256_file

    path = tmp_path / "sample"
    path.write_bytes(b"sample")
    assert hash_file(path) == sha256_file(path)


def test_configs_load_as_yaml() -> None:
    cfg = load_yaml(PATHS.configs / "model" / "resnet18.yaml")
    assert cfg["architecture"] == "resnet18"
    assert cfg["head"]["original"] == 62
    assert cfg["head"]["retrained"] == 61


def test_canonical_json_is_stable() -> None:
    payload = {"b": 1, "a": [2, 3]}
    assert canonical_json_bytes(payload) == canonical_json_bytes({"a": [2, 3], "b": 1})
    assert sha256_text("x") == sha256_text("x")


def test_set_seed_is_reproducible_on_cpu() -> None:
    def draw() -> list[float]:
        set_seed(0)
        return torch.randn(4).tolist()

    assert draw() == draw()
