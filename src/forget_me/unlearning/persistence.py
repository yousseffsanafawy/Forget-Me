"""Verified local and persistent files for a single tuning session."""

from __future__ import annotations

import json
import os
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from forget_me.utils.hashing import canonical_json_bytes, sha256_file


def json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _write(destination: Path, source: bytes | Path, *, replace: bool = False) -> str:
    """Publish a closed file, checking the destination against the original bytes."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not replace and destination.exists():
        raise FileExistsError(destination.name)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        if isinstance(source, Path):
            with source.open("rb") as original:
                shutil.copyfileobj(original, stream)
        else:
            stream.write(source)
        stream.flush()
        os.fsync(stream.fileno())
    if not replace and destination.exists():
        raise FileExistsError(destination.name)
    temporary.replace(destination)
    digest = sha256_file(destination)
    if isinstance(source, bytes) and digest != sha256(source).hexdigest():
        raise ValueError(f"Write verification failed: {destination.name}")
    return digest


def verify(path: Path, expected: str) -> None:
    if not path.is_file() or sha256_file(path) != expected:
        raise ValueError(f"Missing or corrupt artifact: {path.name}")


class Session:
    """The persistent manifest is authoritative. The runtime directory is disposable."""

    def __init__(self, local: Path, persistent: Path, *, resume: bool):
        self.local = local.resolve()
        self.persistent = persistent.resolve()
        if self.local.is_relative_to(self.persistent) or self.persistent.is_relative_to(self.local):
            raise ValueError("Local and persistent session roots must be disjoint")
        if self.local.exists() or (
            not resume and self.persistent.exists() and any(self.persistent.iterdir())
        ):
            raise FileExistsError("A fresh session directory is required")
        if resume:
            if not (self.persistent / "run_manifest.json").is_file():
                raise ValueError("No persistent manifest to resume")
        else:
            # The notebook's read-back probe leaves an empty directory.
            (self.persistent / "runs").mkdir(parents=True)
        self.local.mkdir(parents=True)

    def save(self, relative: str, contents: bytes, *, replace: bool = False) -> str:
        local = self.local / relative
        digest = _write(local, contents, replace=replace)
        self.publish(relative, digest, replace=replace)
        return digest

    def publish(self, relative: str, digest: str, *, replace: bool = False) -> None:
        actual = _write(self.persistent / relative, self.local / relative, replace=replace)
        if actual != digest:
            raise ValueError(f"Persistent checksum mismatch: {relative}")

    def restore(self, relative: str, digest: str) -> Path:
        source = self.persistent / relative
        verify(source, digest)
        local = self.local / relative
        if _write(local, source) != digest:
            raise ValueError(f"Local checksum mismatch: {relative}")
        return local

    def save_manifest(self, manifest: dict) -> None:
        # A single replacement keeps the progress record and its checksum together.
        digest = sha256(canonical_json_bytes(manifest)).hexdigest()
        self.save(
            "run_manifest.json", json_bytes({**manifest, "manifest_sha256": digest}), replace=True
        )

    def load_manifest(self) -> dict:
        manifest = json.loads((self.persistent / "run_manifest.json").read_bytes())
        expected = manifest.pop("manifest_sha256", None)
        if expected != sha256(canonical_json_bytes(manifest)).hexdigest():
            raise ValueError("Corrupt session manifest")
        return manifest
