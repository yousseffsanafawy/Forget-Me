"""Sprint 1.4 - split regeneration and isolation checks.

The split is rebuilt from `data/raw/lfw_home/lfw_funneled` (not from the local
splits.json) and compared with the committed SHA-256 sidecar. All tests skip when
the LFW data or the sidecar is absent, so a fresh clone without data still passes.
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict

import pytest

from forget_me.data.split import build_document, build_splits, dumps
from forget_me.utils.config import PATHS

DATA = PATHS.raw / "lfw_home" / "lfw_funneled"
SIDECAR = PATHS.splits / "splits.json.sha256"
SPLITS = PATHS.splits / "splits.json"
MANIFEST = PATHS.manifests / "images.csv"

requires_data = pytest.mark.skipif(
    not (DATA.is_dir() and SIDECAR.is_file()),
    reason=(
        "LFW data or splits.json.sha256 absent "
        "(run scripts/audit_lfw.py and scripts/build_splits.py)"
    ),
)


def _rows_from_disk() -> list[dict]:
    return [
        {"relative_path": path.relative_to(PATHS.raw).as_posix(), "identity": path.parent.name}
        for path in sorted(DATA.rglob("*.jpg"))
    ]


def _regenerated() -> tuple[list[dict], dict[str, list[dict]], str]:
    classes, splits = build_splits(_rows_from_disk())
    document = build_document(classes, splits)
    digest = hashlib.sha256(dumps(document).encode("utf-8")).hexdigest()
    return classes, splits, digest


def _committed_digest() -> str:
    return SIDECAR.read_text(encoding="utf-8").splitlines()[0].split()[0]


@requires_data
def test_regenerated_split_matches_committed_hash() -> None:
    _, _, digest = _regenerated()
    assert digest == _committed_digest()


@requires_data
def test_local_splits_json_matches_regeneration() -> None:
    if not SPLITS.is_file():
        pytest.skip("splits.json not present locally")
    _, _, digest = _regenerated()
    assert hashlib.sha256(SPLITS.read_bytes()).hexdigest() == digest


@requires_data
def test_every_image_in_exactly_one_partition() -> None:
    _, splits, _ = _regenerated()
    samples = [sample for partition in splits for sample in splits[partition]]
    paths = [sample["path"] for sample in samples]
    assert len(paths) == len(set(paths)), "an image appears in more than one partition"
    assert set(sample["partition"] for sample in samples) == {"train", "val", "probe", "test"}
    assert all(sample["partition"] in {"train", "val", "probe", "test"} for sample in samples)


@requires_data
def test_no_exact_duplicate_across_partitions() -> None:
    if not MANIFEST.is_file():
        pytest.skip("manifest absent")
    with MANIFEST.open(encoding="utf-8", newline="") as fh:
        hashes = {row["relative_path"]: row["sha256"] for row in csv.DictReader(fh)}

    _, splits, _ = _regenerated()
    owners: dict[str, set[str]] = defaultdict(set)
    for partition, samples in splits.items():
        for sample in samples:
            digest = hashes.get(sample["path"])
            if digest is not None:
                owners[digest].add(partition)

    clashes = {digest: partitions for digest, partitions in owners.items() if len(partitions) > 1}
    assert not clashes, f"{len(clashes)} image hashes span multiple partitions"