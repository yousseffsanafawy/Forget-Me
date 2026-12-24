"""Sprint 1.4 - manifest and target-list integrity checks.

Skips cleanly when the LFW manifest or the split artifacts are absent (fresh
clone without data), per SPRINTS 1.4 / the user's rule for test_split_isolation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from forget_me.utils.config import PATHS

MANIFEST = PATHS.manifests / "images.csv"
MANIFEST_SHA = PATHS.manifests / "images.csv.sha256"
SPLITS = PATHS.splits / "splits.json"
TARGETS = PATHS.splits / "targets.json"
NAME_MAP = PATHS.splits / "name_map.json"
LFW_DIR = PATHS.raw / "lfw_home" / "lfw_funneled"

requires_manifest = pytest.mark.skipif(
    not (MANIFEST.is_file() and LFW_DIR.is_dir()),
    reason="LFW manifest or images absent (run scripts/audit_lfw.py)",
)
requires_split = pytest.mark.skipif(
    not (SPLITS.is_file() and TARGETS.is_file()),
    reason="splits.json/targets.json absent (run scripts/build_splits.py)",
)


def _rows() -> list[dict]:
    with MANIFEST.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _sidecar_digest(path: Path) -> str:
    return path.read_text(encoding="utf-8").splitlines()[0].split()[0]


@requires_manifest
def test_manifest_sidecar_matches_manifest() -> None:
    assert MANIFEST_SHA.is_file(), "missing images.csv.sha256 sidecar"
    assert _sidecar_digest(MANIFEST_SHA) == hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


@requires_manifest
def test_manifest_paths_unique_and_resolvable() -> None:
    paths = [row["relative_path"] for row in _rows()]
    assert len(paths) == len(set(paths)), "duplicate relative_path in manifest"
    missing = [path for path in paths if not (PATHS.raw / path).is_file()]
    assert not missing, f"{len(missing)} missing files, e.g. {missing[:3]}"


@requires_manifest
def test_manifest_covers_every_funneled_image() -> None:
    on_disk = {path.relative_to(PATHS.raw).as_posix() for path in LFW_DIR.rglob("*.jpg")}
    assert {row["relative_path"] for row in _rows()} == on_disk


@requires_split
def test_split_totals_and_class_ids() -> None:
    document = json.loads(SPLITS.read_text(encoding="utf-8"))
    counts = Counter(sample["partition"] for sample in document["samples"])
    assert counts == {"train": 1823, "val": 299, "probe": 299, "test": 602}
    assert len(document["classes"]) == 62
    assert [cls["public_id"] for cls in document["classes"]] == [f"P{i:02d}" for i in range(62)]


@requires_split
def test_targets_json_holds_public_ids_only() -> None:
    text = TARGETS.read_text(encoding="utf-8")
    assert "lfw_home" not in text and ".jpg" not in text, "targets.json contains a path"
    document = json.loads(text)
    ids = document["target_public_ids"] + document["candidate_public_ids"]
    assert ids, "empty target list"
    assert all(re.fullmatch(r"P\d{2}", pid) for pid in ids)
    assert re.fullmatch(r"P\d{2}", document["pilot_target_public_id"])
    assert document["pilot_target_public_id"] == document["target_public_ids"][0]


@requires_split
def test_class_mapping_roundtrip_with_local_name_map() -> None:
    if not NAME_MAP.is_file():
        pytest.skip("name_map.json not present locally")
    name_map = json.loads(NAME_MAP.read_text(encoding="utf-8"))
    document = json.loads(SPLITS.read_text(encoding="utf-8"))
    by_public = {cls["public_id"]: cls for cls in document["classes"]}
    for public_id, entry in name_map.items():
        assert public_id in by_public
        assert by_public[public_id]["identity"] == entry["identity"]
        assert by_public[public_id]["class_index"] == entry["class_index"]
