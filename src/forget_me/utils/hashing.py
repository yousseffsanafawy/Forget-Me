"""Stable content hashing for manifests and run metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_json_bytes(payload: Any) -> bytes:
    """Stable JSON bytes: sorted keys, no spaces, UTF-8."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_manifest_rows(rows: list[dict], *, key_fields: tuple[str, ...] | None = None) -> str:
    """Hash of manifest content, stable across re-serialisation.

    If `key_fields` is given, rows are ordered by those fields first so a benign rewrite
    (different column order / formatting) does not change the hash.
    """
    if key_fields:
        rows = sorted(rows, key=lambda r: tuple(r[f] for f in key_fields))
    return sha256_text(canonical_json_bytes(rows).decode("utf-8"))
