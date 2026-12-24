#!/usr/bin/env python
"""Sprint 1.3 - build the frozen split and the D2 target list.

Writes
------
data/splits/splits.json            local only (paths contain names)
data/splits/splits.json.sha256     committed (hash only)
data/splits/targets.json           committed (public IDs P## only, no names)
data/splits/name_map.json          local only (public ID <-> name)

Run from the repository root:

    python scripts/build_splits.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from forget_me.data.split import PARTITIONS, build_document, build_splits, dumps, select_targets
from forget_me.utils.config import PATHS
from forget_me.utils.hashing import sha256_file

MANIFEST = PATHS.manifests / "images.csv"
NEAR_CSV = PATHS.root / "data" / "duplicates" / "near.csv"
PAIR_HASHES = PATHS.root / "data" / "duplicates" / "near_pairs_sha256.csv"
SPLITS = PATHS.splits / "splits.json"
SPLITS_SHA = PATHS.splits / "splits.json.sha256"
TARGETS = PATHS.splits / "targets.json"
NAME_MAP = PATHS.splits / "name_map.json"

MIN_IMAGES = 20
SPLIT_SEED = 42
EXPECTED_TOTALS = {"train": 1823, "val": 299, "probe": 299, "test": 602}
EXPECTED_TARGETS = ["P25", "P21", "P24", "P05", "P58"]


def read_manifest() -> list[dict]:
    if not MANIFEST.is_file():
        raise SystemExit(f"ERROR: manifest not found: {MANIFEST} (run scripts/audit_lfw.py first)")
    with MANIFEST.open(encoding="utf-8", newline="") as fh:
        rows = [
            {"relative_path": row["relative_path"], "identity": row["identity"]}
            for row in csv.DictReader(fh)
        ]
    return rows


def read_pairs() -> list[tuple[str, str]]:
    """Flagged pairs in audit order.

    Uses the local name-bearing report when present; otherwise the committed
    name-free SHA-256 pair list, resolved through the manifest, so a fresh clone
    or Colab session can rebuild the same split.
    """
    if NEAR_CSV.is_file():
        with NEAR_CSV.open(encoding="utf-8", newline="") as fh:
            return [(row["path_a"], row["path_b"]) for row in csv.DictReader(fh)]
    if PAIR_HASHES.is_file() and MANIFEST.is_file():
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
    return []


def write_sidecar(path: Path) -> str:
    digest = sha256_file(path)
    rel = path.relative_to(PATHS.root).as_posix()
    path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {rel}\n", encoding="utf-8")
    return digest


def main() -> int:
    rows = read_manifest()
    pairs = read_pairs()
    classes, splits, repairs = build_splits(
        rows,
        min_images=MIN_IMAGES,
        split_seed=SPLIT_SEED,
        flagged_pairs=pairs,
    )
    totals = {partition: len(splits[partition]) for partition in PARTITIONS}

    print(f"identities={len(classes)} images={sum(totals.values())} totals={totals}")
    print(f"repaired cross-partition pairs={len(repairs)}")
    for a, b, non_train, replacement in repairs:
        print(f"  {non_train} -> train; {replacement} -> vacated  (pair {a} <-> {b})")
    if totals != EXPECTED_TOTALS:
        print(f"ERROR: split totals {totals} != expected {EXPECTED_TOTALS}; stopping.")
        return 2

    counts = Counter(row["identity"] for row in rows)
    targets = select_targets(classes, counts, threshold=50, n_targets=5, seed=SPLIT_SEED)

    print(f"targets (public IDs): {targets['target_public_ids']}")
    print(f"pilot target: {targets['pilot_target_public_id']}")
    print("target names (terminal only, never committed):")
    for public_id, name in zip(targets["target_public_ids"], targets["target_names"], strict=True):
        print(f"  {public_id}  {name}")

    if targets["target_public_ids"] != EXPECTED_TARGETS:
        print(f"WARNING: targets {targets['target_public_ids']} != expected {EXPECTED_TARGETS}")

    document = build_document(classes, splits, min_images=MIN_IMAGES, split_seed=SPLIT_SEED)
    SPLITS.parent.mkdir(parents=True, exist_ok=True)
    SPLITS.write_text(dumps(document), encoding="utf-8", newline="\n")
    digest = write_sidecar(SPLITS)

    targets_doc = {
        key: targets[key]
        for key in (
            "rule",
            "threshold",
            "split_seed",
            "candidate_public_ids",
            "excluded_largest_public_id",
            "target_public_ids",
            "pilot_target_public_id",
        )
    }
    targets_doc["split_totals"] = totals
    TARGETS.write_text(json.dumps(targets_doc, indent=2) + "\n", encoding="utf-8", newline="\n")

    name_map = {
        cls["public_id"]: {"class_index": cls["class_index"], "identity": cls["identity"]}
        for cls in classes
    }
    NAME_MAP.write_text(
        json.dumps(name_map, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(f"splits sha256={digest} ({SPLITS.relative_to(PATHS.root)})")
    print(f"targets: {TARGETS.relative_to(PATHS.root)} (public IDs only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
