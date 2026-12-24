"""Sprint 1.4 - split regeneration and isolation checks.

The split is rebuilt from `data/raw/lfw_home/lfw_funneled` plus the local duplicate
report (the Gate 1 repair depends on it), and compared with the committed SHA-256
sidecar. All tests skip when the LFW data, the sidecar or the report is absent, so
a fresh clone without data still passes.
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
NEAR_CSV = PATHS.root / "data" / "duplicates" / "near.csv"
PAIR_HASHES = PATHS.root / "data" / "duplicates" / "near_pairs_sha256.csv"

requires_data = pytest.mark.skipif(
    not (DATA.is_dir() and SIDECAR.is_file() and (NEAR_CSV.is_file() or PAIR_HASHES.is_file())),
    reason=(
        "LFW data, split sidecar or duplicate report absent "
        "(run scripts/audit_lfw.py, scripts/audit_duplicates.py and scripts/build_splits.py)"
    ),
)


def _rows_from_disk() -> list[dict]:
    return [
        {"relative_path": path.relative_to(PATHS.raw).as_posix(), "identity": path.parent.name}
        for path in sorted(DATA.rglob("*.jpg"))
    ]


def _flagged_pairs() -> list[tuple[str, str]]:
    if NEAR_CSV.is_file():
        with NEAR_CSV.open(encoding="utf-8", newline="") as fh:
            return [(row["path_a"], row["path_b"]) for row in csv.DictReader(fh)]
    digest_to_path = {
        row["sha256"]: row["relative_path"]
        for row in csv.DictReader(MANIFEST.open(encoding="utf-8", newline=""))
    }
    pairs = []
    with PAIR_HASHES.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            a = digest_to_path.get(row["sha256_a"])
            b = digest_to_path.get(row["sha256_b"])
            if a and b:
                pairs.append((a, b))
    return pairs


def _regenerated() -> tuple[list[dict], dict[str, list[dict]], list[tuple[str, str, str, str]]]:
    classes, splits, repairs = build_splits(
        _rows_from_disk(), flagged_pairs=_flagged_pairs()
    )
    return classes, splits, repairs


def _committed_digest() -> str:
    return SIDECAR.read_text(encoding="utf-8").splitlines()[0].split()[0]


@requires_data
def test_regenerated_split_matches_committed_hash() -> None:
    classes, splits, _ = _regenerated()
    document = build_document(classes, splits)
    digest = hashlib.sha256(dumps(document).encode("utf-8")).hexdigest()
    assert digest == _committed_digest()


@requires_data
def test_local_splits_json_matches_regeneration() -> None:
    if not SPLITS.is_file():
        pytest.skip("splits.json not present locally")
    classes, splits, _ = _regenerated()
    document = build_document(classes, splits)
    assert hashlib.sha256(SPLITS.read_bytes()).hexdigest() == hashlib.sha256(
        dumps(document).encode("utf-8")
    ).hexdigest()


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


@requires_data
def test_every_in_split_flagged_pair_shares_partition() -> None:
    _, splits, _ = _regenerated()
    partitions = {
        sample["path"]: sample["partition"]
        for samples in splits.values()
        for sample in samples
    }
    checked = 0
    for a, b in _flagged_pairs():
        if a in partitions and b in partitions:
            checked += 1
            assert partitions[a] == partitions[b], f"flagged pair crosses partitions: {a} / {b}"
    assert checked > 0, "no flagged pair is inside the 62-identity split"