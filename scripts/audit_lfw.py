#!/usr/bin/env python
"""Sprint 1.1 - download LFW (funneled) and audit the source actually downloaded.

Writes
------
data/manifests/images.csv          per-image record (paths contain person names -> local only)
data/manifests/images.csv.sha256   committed sidecar: hash only, no names
docs/DATA_AUDIT.md                 aggregate report (no names by design)

Run from the repository root:

    python scripts/audit_lfw.py

Download/extraction is delegated to scikit-learn's fetch_lfw_people, which verifies
the archive checksum. The arrays it returns carry no file names, so this script never
builds a manifest from them: it scans the extracted files instead.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import statistics
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import imagehash
import numpy as np
import sklearn
from PIL import Image
from PIL import __version__ as pil_version

from forget_me.utils.config import PATHS
from forget_me.utils.hashing import sha256_file

LFW_SUBDIR = Path("lfw_home") / "lfw_funneled"
DOWNLOAD_MARKER = PATHS.raw / ".lfw_last_download.json"
MANIFEST = PATHS.manifests / "images.csv"
MANIFEST_SHA = PATHS.manifests / "images.csv.sha256"
AUDIT_DOC = PATHS.docs / "DATA_AUDIT.md"

EXPECTED_IMAGES = 13_233
EXPECTED_IDENTITIES = 5_749
THRESHOLDS = (20, 50, 100)
HIST_BINS = [
    (1, 9),
    (10, 19),
    (20, 29),
    (30, 49),
    (50, 99),
    (100, 149),
    (150, 199),
    (200, 299),
    (300, 10**6),
]


def _download() -> dict:
    """Trigger sklearn's download/extract in a child process (arrays not needed here)."""
    child = (
        "import json, os\n"
        "import sklearn.datasets._lfw as lfw\n"
        "from sklearn.datasets import fetch_lfw_people\n"
        "sizes = {}\n"
        "orig_remove = lfw.remove\n"
        "def _remove(path):\n"
        "    try:\n"
        "        if str(path).endswith('.tgz'):\n"
        "            sizes['tarball_bytes'] = os.path.getsize(path)\n"
        "    except OSError:\n"
        "        pass\n"
        "    return orig_remove(path)\n"
        "lfw.remove = _remove\n"
        f"fetch_lfw_people(data_home={str(PATHS.raw)!r}, funneled=True, "
        "download_if_missing=True, min_faces_per_person=0, resize=None)\n"
        "print('LFW_CHILD ' + json.dumps(sizes))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", child], capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"LFW download failed:\n{proc.stderr[-2000:]}")
    for line in proc.stdout.splitlines():
        if line.startswith("LFW_CHILD "):
            info = json.loads(line[len("LFW_CHILD ") :])
            if info.get("tarball_bytes"):
                DOWNLOAD_MARKER.parent.mkdir(parents=True, exist_ok=True)
                DOWNLOAD_MARKER.write_text(json.dumps(info), encoding="utf-8")
            return info
    return {}


def build_manifest(root: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(root.rglob("*.jpg")):
        raw = path.read_bytes()
        with Image.open(path) as im:
            phash = str(imagehash.phash(im))
            width, height = im.size
        rows.append(
            {
                "relative_path": path.relative_to(PATHS.raw).as_posix(),
                "identity": path.parent.name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "phash": phash,
                "width": width,
                "height": height,
                "bytes": len(raw),
            }
        )
    return rows


def write_manifest(rows: list[dict]) -> str:
    PATHS.manifests.mkdir(parents=True, exist_ok=True)
    fields = ["relative_path", "identity", "sha256", "phash", "width", "height", "bytes"]
    with MANIFEST.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    digest = sha256_file(MANIFEST)
    rel = MANIFEST.relative_to(PATHS.root).as_posix()
    MANIFEST_SHA.write_text(f"{digest}  {rel}\n", encoding="utf-8")
    return digest


def split_totals(sizes: list[int]) -> dict[str, int]:
    totals = {"train": 0, "val": 0, "probe": 0, "test": 0}
    for n in sizes:
        n_test, n_val, n_probe = round(0.2 * n), round(0.1 * n), round(0.1 * n)
        totals["test"] += n_test
        totals["val"] += n_val
        totals["probe"] += n_probe
        totals["train"] += n - (n_test + n_val + n_probe)
    return totals


def histogram(sizes: list[int]) -> list[tuple[str, int]]:
    counts = {f"{lo}-{hi if hi < 10**6 else '+'}": 0 for lo, hi in HIST_BINS}
    for n in sizes:
        for lo, hi in HIST_BINS:
            if lo <= n <= hi:
                counts[f"{lo}-{hi if hi < 10**6 else '+'}"] += 1
                break
    return list(counts.items())


def main() -> int:
    PATHS.docs.mkdir(parents=True, exist_ok=True)
    root = PATHS.raw / LFW_SUBDIR
    download_info: dict = {}
    if not root.is_dir():
        download_info = _download()
        if not root.is_dir():
            print(f"ERROR: {root} still missing after download", flush=True)
            return 2
        print(
            "Downloaded LFW funneled archive: "
            f"{download_info.get('tarball_bytes', 'unknown')} bytes"
        )

    if not download_info and DOWNLOAD_MARKER.is_file():
        download_info = json.loads(DOWNLOAD_MARKER.read_text(encoding="utf-8"))

    rows = build_manifest(root)
    digest = write_manifest(rows)

    counts = Counter(row["identity"] for row in rows)
    sizes = sorted(counts.values())
    n_images = len(rows)
    n_identities = len(counts)
    total_bytes = sum(row["bytes"] for row in rows)

    print(f"images={n_images} identities={n_identities} bytes={total_bytes}")
    print(f"manifest sha256={digest}")

    if (n_images, n_identities) != (EXPECTED_IMAGES, EXPECTED_IDENTITIES):
        print(
            "ERROR: source counts differ from the documented LFW totals "
            f"({EXPECTED_IMAGES} images / {EXPECTED_IDENTITIES} identities); "
            "stopping before any split is built.",
            flush=True,
        )
        return 2

    qs = statistics.quantiles(sizes, n=4) if len(sizes) >= 4 else [0, 0, 0]
    dist = {
        "min": sizes[0],
        "q1": qs[0],
        "median": statistics.median(sizes),
        "mean": statistics.fmean(sizes),
        "q3": qs[2],
        "max": sizes[-1],
    }

    tarball = download_info.get("tarball_bytes")
    lines = [
        "# DATA AUDIT — LFW funneled",
        "",
        f"Generated: {datetime.now(UTC).isoformat(timespec='seconds')} (UTC)",
        "Generated by `scripts/audit_lfw.py`; every number below comes from that run.",
        "",
        "## Source",
        "",
        "- Library: scikit-learn `fetch_lfw_people(funneled=True, download_if_missing=True)`",
        "- Archive: `lfw-funneled.tgz` (figshare file 5976015),",
        "  checksum `b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a`"
        " (verified by scikit-learn)",
        "- Extracted to: `data/raw/lfw_home/lfw_funneled/<Name>/` (local only, git-ignored)",
        f"- Versions: Python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
        f"numpy {np.__version__}, Pillow {pil_version}",
        "",
        "## Download size",
        "",
        "- Archive transferred: "
        + (
            f"{tarball:,} bytes ({tarball / 1024 / 1024:.1f} MiB)"
            if tarball
            else "not recorded (data was already present)"
        ),
        f"- Extracted dataset on disk: {total_bytes:,} bytes ({total_bytes / 1024 / 1024:.1f} MiB)",
        f"- Image files: {n_images:,}",
        "- scikit-learn deletes the tarball after extraction; the size above is reported by the",
        "  download child process before deletion.",
        "",
        "## Totals",
        "",
        f"- Identities: {n_identities:,} (expected {EXPECTED_IDENTITIES:,})",
        f"- Images: {n_images:,} (expected {EXPECTED_IMAGES:,})",
        "",
        "## Per-identity count distribution",
        "",
        "| statistic | images |",
        "|---|---|",
        f"| min | {dist['min']:.0f} |",
        f"| q1 | {dist['q1']:.0f} |",
        f"| median | {dist['median']:.0f} |",
        f"| mean | {dist['mean']:.2f} |",
        f"| q3 | {dist['q3']:.0f} |",
        f"| max | {dist['max']:.0f} |",
        "",
        "Histogram (identities per bucket):",
        "",
        "| images per identity | identities |",
        "|---|---|",
    ]
    lines += [f"| {label} | {count} |" for label, count in histogram(sizes)]

    lines += [
        "",
        "## Feasible split counts per threshold",
        "",
        "Per-identity 60/10/10/20 train/probe/val/test split (SPRINTS §4.1 rounding),",
        "summed over every identity at or above the threshold:",
        "",
        "| threshold | identities | images | train | val | probe | test |",
        "|---|---|---|---|---|---|---|",
    ]
    for threshold in THRESHOLDS:
        selected = [n for n in sizes if n >= threshold]
        totals = split_totals(selected)
        lines.append(
            f"| {threshold}+ | {len(selected)} | {sum(selected)} | {totals['train']} | "
            f"{totals['val']} | {totals['probe']} | {totals['test']} |"
        )

    lines += [
        "",
        "## Manifest",
        "",
        f"- Rows: {len(rows):,}",
        f"- SHA-256: `{digest}`",
        "- Columns: `relative_path`, `identity`, `sha256`, `phash`, `width`, `height`, `bytes`",
        "- The manifest contains person names (it is the path list) and is git-ignored;",
        "  only its `.sha256` sidecar is committed.",
        "",
        "This file deliberately contains no identity names. Duplicate pairs and the",
        "name-to-public-ID map stay local (`data/duplicates/`, `data/splits/name_map.json`).",
        "",
    ]
    AUDIT_DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {AUDIT_DOC.relative_to(PATHS.root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
