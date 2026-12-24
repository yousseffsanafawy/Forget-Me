"""Deterministic per-identity splits and D2 target selection.

Implements SPRINTS §4.1 (split function, one split seed, class-index order) and
§2 D2 (five targets from the 50+ group, excluding the largest identity, seeded
with np.random.default_rng(42)).

The split contains person names in its paths, so it is written to a local,
git-ignored file; only its SHA-256 sidecar is committed.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

PARTITIONS: tuple[str, str, str, str] = ("train", "val", "probe", "test")


def split_identity(files: list[str], rng: np.random.Generator) -> dict[str, list[str]]:
    """Exact SPRINTS §4.1 split for one identity (60% train / 10% val / 10% probe / 20% test)."""
    files = [files[i] for i in rng.permutation(len(files))]
    n = len(files)
    n_test, n_val, n_probe = round(0.2 * n), round(0.1 * n), round(0.1 * n)
    a, b, c = n_test, n_test + n_val, n_test + n_val + n_probe
    return {"test": files[:a], "val": files[a:b], "probe": files[b:c], "train": files[c:]}


def select_identities(rows: Iterable[Mapping[str, str]], min_images: int = 20) -> list[str]:
    """Identities with at least `min_images` images, sorted alphabetically (class order)."""
    counts = Counter(row["identity"] for row in rows)
    return sorted(name for name, n in counts.items() if n >= min_images)


REPAIR_SEED = 42


def _partition_of(splits: dict[str, list[dict]], path: str) -> str | None:
    for partition, samples in splits.items():
        if any(sample["path"] == path for sample in samples):
            return partition
    return None


def _relocate(splits: dict[str, list[dict]], path: str, target: str) -> None:
    for samples in splits.values():
        for index, sample in enumerate(samples):
            if sample["path"] == path:
                del samples[index]
                sample["partition"] = target
                splits[target].append(sample)
                return
    raise KeyError(path)


def _per_identity_counts(splits: dict[str, list[dict]]) -> dict[int, Counter]:
    counts: dict[int, Counter] = defaultdict(Counter)
    for samples in splits.values():
        for sample in samples:
            counts[sample["class_index"]][sample["partition"]] += 1
    return counts


def apply_duplicate_repair(
    splits: dict[str, list[dict]],
    pairs: Iterable[tuple[str, str]],
    seed: int = REPAIR_SEED,
) -> list[tuple[str, str, str, str]]:
    """Resolve cross-partition flagged pairs with the Gate 1 rule.

    For each pair in the given order: move the non-train image into train, then
    move one train image of the same identity that belongs to no flagged pair
    into the vacated partition. One RNG (default_rng(seed)) is reused for all
    picks, so the result is fully deterministic. Pairs that are already in the
    same partition, or whose images are outside the 20+ subset, are skipped.
    """
    pairs = list(pairs)
    flagged = {path for pair in pairs for path in pair}
    rng = np.random.default_rng(seed)
    repaired: list[tuple[str, str, str, str]] = []

    for pair in pairs:
        a, b = pair
        pa, pb = _partition_of(splits, a), _partition_of(splits, b)
        if pa is None or pb is None or pa == pb:
            continue
        if pa == "train":
            non_train, vacated = b, pb
        elif pb == "train":
            non_train, vacated = a, pa
        else:
            raise ValueError(f"pair {pair} has no train image; the Gate 1 rule is undefined")

        _relocate(splits, non_train, "train")
        class_index = next(
            sample["class_index"] for sample in splits["train"] if sample["path"] == non_train
        )
        candidates = [
            sample["path"]
            for sample in splits["train"]
            if sample["class_index"] == class_index and sample["path"] not in flagged
        ]
        if not candidates:
            raise RuntimeError(f"no unpaired train image for class {class_index}")
        replacement = candidates[int(rng.integers(len(candidates)))]
        _relocate(splits, replacement, vacated)
        repaired.append((a, b, non_train, replacement))

    return repaired


def build_splits(
    rows: Iterable[Mapping[str, str]],
    min_images: int = 20,
    split_seed: int = 42,
    flagged_pairs: Iterable[tuple[str, str]] = (),
) -> tuple[list[dict], dict[str, list[dict]], list[tuple[str, str, str, str]]]:
    """Return (classes, splits, repairs) for the 20+ subset.

    One rng is created and reused while looping identities in class-index order,
    exactly as specified in SPRINTS §4.1. `flagged_pairs` are the near-duplicate
    pairs from the audit; cross-partition pairs are resolved by the Gate 1 rule
    (see apply_duplicate_repair) before the document is built.
    """
    rows = list(rows)
    identities = select_identities(rows, min_images)
    files: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        files[row["identity"]].append(row["relative_path"])
    for name in files:
        files[name].sort()

    rng = np.random.default_rng(split_seed)
    splits: dict[str, list[dict]] = {partition: [] for partition in PARTITIONS}
    classes: list[dict] = []
    for index, name in enumerate(identities):
        public_id = f"P{index:02d}"
        parts = split_identity(files[name], rng)
        classes.append(
            {
                "class_index": index,
                "public_id": public_id,
                "identity": name,
                "n_images": len(files[name]),
            }
        )
        for partition in PARTITIONS:
            for path in parts[partition]:
                splits[partition].append(
                    {
                        "path": path,
                        "class_index": index,
                        "public_id": public_id,
                        "partition": partition,
                    }
                )

    before = _per_identity_counts(splits)
    repairs = (
        apply_duplicate_repair(splits, flagged_pairs, seed=REPAIR_SEED)
        if flagged_pairs
        else []
    )
    if _per_identity_counts(splits) != before:
        raise RuntimeError("duplicate repair changed a per-identity partition total")

    return classes, splits, repairs


def select_targets(
    classes: list[dict],
    counts: Mapping[str, int],
    threshold: int = 50,
    n_targets: int = 5,
    seed: int = 42,
) -> dict[str, object]:
    """D2: five targets from the 50+ group, excluding the largest identity."""
    by_name = {cls["identity"]: cls for cls in classes}
    eligible = sorted(name for name in counts if counts[name] >= threshold and name in by_name)
    largest = max(eligible, key=lambda name: (counts[name], name))
    others = [name for name in eligible if name != largest]
    chosen = np.random.default_rng(seed).choice(others, size=n_targets, replace=False)
    chosen = [str(name) for name in chosen]
    return {
        "rule": (
            "D2: np.random.default_rng(42).choice(sorted 50+ identities excluding the "
            "largest, 5, replace=False)"
        ),
        "threshold": threshold,
        "split_seed": 42,
        "candidate_public_ids": [by_name[name]["public_id"] for name in eligible],
        "excluded_largest_public_id": by_name[largest]["public_id"],
        "target_public_ids": [by_name[name]["public_id"] for name in chosen],
        "pilot_target_public_id": by_name[chosen[0]]["public_id"],
        # Local-only names: never written to targets.json (public IDs only).
        "target_names": chosen,
    }


def build_document(
    classes: list[dict],
    splits: dict[str, list[dict]],
    min_images: int = 20,
    split_seed: int = 42,
) -> dict[str, Any]:
    """The full splits.json document (deterministic key order and formatting)."""
    return {
        "split_seed": split_seed,
        "min_images_per_identity": min_images,
        "partitions": list(PARTITIONS),
        "classes": classes,
        "samples": [sample for partition in PARTITIONS for sample in splits[partition]],
    }


def dumps(document: dict) -> str:
    """Canonical file bytes: indent 2, stable key order, trailing newline."""
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"