#!/usr/bin/env python
"""Sprint 1.2 - exact and near-duplicate audit over the LFW manifest.

Exact : same SHA-256.
Near  : perceptual hash (imagehash.phash, 64-bit) with Hamming distance <= 4.

Writes (local only - paths contain person names):
data/duplicates/exact.csv
data/duplicates/near.csv
and committed SHA-256 sidecars for each.

Run from the repository root:

    python scripts/audit_duplicates.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from forget_me.utils.config import PATHS
from forget_me.utils.hashing import sha256_file

MANIFEST = PATHS.manifests / "images.csv"
OUT_DIR = PATHS.root / "data" / "duplicates"
EXACT_CSV = OUT_DIR / "exact.csv"
NEAR_CSV = OUT_DIR / "near.csv"
NEAR_MAX_HAMMING = 4
CHUNK = 1024


def load_rows() -> list[dict]:
    if not MANIFEST.is_file():
        raise SystemExit(f"ERROR: manifest not found: {MANIFEST} (run scripts/audit_lfw.py first)")
    with MANIFEST.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def exact_pairs(rows: list[dict]) -> list[tuple[str, str, str]]:
    by_hash: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        by_hash[row["sha256"]].append(row["relative_path"])
    pairs = []
    for digest in sorted(by_hash):
        paths = sorted(by_hash[digest])
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                pairs.append((paths[i], paths[j], digest))
    return pairs


def near_pairs(rows: list[dict]) -> list[tuple[str, str, int]]:
    hashes = np.array([int(row["phash"], 16) for row in rows], dtype=np.uint64)
    paths = [row["relative_path"] for row in rows]
    found: list[tuple[str, str, int]] = []
    for start in range(0, len(hashes), CHUNK):
        block = hashes[start : start + CHUNK]
        distances = np.bitwise_count(block[:, None] ^ hashes[None, :])
        idxs, jdxs = np.nonzero((distances > 0) & (distances <= NEAR_MAX_HAMMING))
        for i, j in zip(idxs, jdxs, strict=True):
            gi = start + int(i)
            gj = int(j)
            if gj <= gi:
                continue
            found.append((paths[gi], paths[gj], int(distances[i, j])))
    found.sort()
    return found


def write_csv(path: Path, header: list[str], rows: list[tuple]) -> str:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    digest = sha256_file(path)
    rel = path.relative_to(PATHS.root).as_posix()
    path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {rel}\n", encoding="utf-8")
    return digest


def main() -> int:
    rows = load_rows()
    exact = exact_pairs(rows)
    near = near_pairs(rows)

    digest_exact = write_csv(EXACT_CSV, ["path_a", "path_b", "sha256"], exact)
    digest_near = write_csv(NEAR_CSV, ["path_a", "path_b", "hamming"], near)

    print(f"images={len(rows)}")
    print(f"exact duplicate pairs={len(exact)} sha256={digest_exact}")
    print(f"near-duplicate pairs (hamming<={NEAR_MAX_HAMMING})={len(near)} sha256={digest_near}")
    if near:
        worst = max(near, key=lambda item: item[2])
        print(f"largest phash distance in near list={worst[2]}")
    print(f"wrote {EXACT_CSV.relative_to(PATHS.root)} and {NEAR_CSV.relative_to(PATHS.root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
