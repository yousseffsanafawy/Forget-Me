"""Backup/restore helpers for the Colab/Kaggle pilot workflow.

The pilot regenerates git-ignored manifests/splits and rewrites tracked reports
(``docs/DATA_AUDIT.md`` and the split/manifest sidecars). Before training, the
notebook backs up every generated artifact outside the repository, restores only
the tracked generated files from ``HEAD``, and leaves the ignored generated data
in place. The backup is later persisted alongside the run outputs.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forget_me.utils.hashing import sha256_file

TRACKED_GENERATED: tuple[str, ...] = (
    "docs/DATA_AUDIT.md",
    "data/manifests/images.csv.sha256",
    "data/splits/targets.json",
    "data/splits/splits.json.sha256",
)

IGNORED_GENERATED: tuple[str, ...] = (
    "data/manifests/images.csv",
    "data/splits/splits.json",
    "data/splits/name_map.json",
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _require_files(repo: Path, paths: tuple[str, ...]) -> None:
    missing = [rel for rel in paths if not (repo / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"missing generated artifacts: {', '.join(missing)}")


def _assert_tracked(repo: Path, paths: tuple[str, ...]) -> None:
    proc = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--error-unmatch", "--", *paths],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"tracked generated files are not all tracked:\n{proc.stderr.strip()}")


def _write_backup(backup_dir: Path, repo: Path, files: tuple[str, ...]) -> dict[str, str]:
    hashes = {rel: sha256_file(repo / rel) for rel in files}
    backup_dir.mkdir(parents=True)  # fail rather than overwrite an existing backup
    for rel in files:
        dst = backup_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / rel, dst)
    for rel, digest in hashes.items():
        if sha256_file(backup_dir / rel) != digest:
            raise RuntimeError(f"backup verification failed for {rel}")

    sums_path = backup_dir / "SHA256SUMS"
    sums_path.write_text(
        "".join(f"{hashes[rel]}  {rel}\n" for rel in sorted(hashes)),
        encoding="utf-8",
    )
    return hashes


def backup_and_restore_generated(
    *,
    repo: Path,
    backup_dir: Path,
    target_commit: str,
    committed_split_sha256: str,
    rebuilt_split_sha256: str,
    tracked: tuple[str, ...] = TRACKED_GENERATED,
    ignored: tuple[str, ...] = IGNORED_GENERATED,
) -> dict[str, Any]:
    """Back up generated artifacts, restore tracked ones from HEAD, preserve ignored ones.

    ``backup_dir`` must not exist and must be outside ``repo``. Only ``tracked``
    paths are passed to ``git restore``; ignored paths are never passed to git.
    ``committed_split_sha256`` must be the sidecar hash at HEAD, not a dirty
    working-tree copy.
    """
    repo = Path(repo).resolve()
    backup_dir = Path(backup_dir).resolve()
    if backup_dir == repo or backup_dir.is_relative_to(repo):
        raise ValueError(f"backup directory must be outside the repository: {backup_dir}")
    if backup_dir.exists():
        raise FileExistsError(f"backup directory already exists: {backup_dir}")
    if committed_split_sha256 != rebuilt_split_sha256:
        raise ValueError(
            "split hash mismatch before backup: "
            f"committed={committed_split_sha256} rebuilt={rebuilt_split_sha256}"
        )

    _require_files(repo, tracked)
    _require_files(repo, ignored)
    _assert_tracked(repo, tracked)

    head_sidecar = _git(repo, "show", "HEAD:data/splits/splits.json.sha256").split()[0]
    if committed_split_sha256 != head_sidecar:
        raise RuntimeError(
            "committed split sidecar does not match HEAD; refusing: "
            f"committed={committed_split_sha256} HEAD={head_sidecar}"
        )
    head_before = _git(repo, "rev-parse", "HEAD")
    if head_before != target_commit:
        raise RuntimeError(f"HEAD {head_before} != target {target_commit}")

    current_split = sha256_file(repo / "data/splits/splits.json")
    if current_split != head_sidecar:
        raise RuntimeError(
            "ignored split JSON does not match the committed sidecar: "
            f"{current_split} != {head_sidecar}"
        )

    hashes = _write_backup(backup_dir, repo, tracked + ignored)
    sums_path = backup_dir / "SHA256SUMS"
    metadata = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "repo": str(repo),
        "backup_dir": str(backup_dir),
        "target_commit": target_commit,
        "committed_split_sha256": committed_split_sha256,
        "rebuilt_split_sha256": rebuilt_split_sha256,
        "split_sha256": current_split,
        "tracked": list(tracked),
        "ignored": list(ignored),
        "files": hashes,
        "sha256sums_sha256": sha256_file(sums_path),
    }
    (backup_dir / "backup_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "restore",
            "--source=HEAD",
            "--staged",
            "--worktree",
            "--",
            *tracked,
        ],
        check=True,
    )

    head_after = _git(repo, "rev-parse", "HEAD")
    if head_after != target_commit:
        raise RuntimeError(f"HEAD changed during restore: {head_before} -> {head_after}")
    status = _git(repo, "status", "--porcelain")
    if status:
        raise RuntimeError(f"worktree not clean after restoring generated reports:\n{status}")

    split_sha256 = sha256_file(repo / "data/splits/splits.json")
    if split_sha256 != committed_split_sha256:
        raise RuntimeError(
            f"ignored split JSON changed during restore: {split_sha256} != {committed_split_sha256}"
        )
    sidecar_lines = (
        (repo / "data/splits/splits.json.sha256").read_text(encoding="utf-8").splitlines()
    )
    if not sidecar_lines:
        raise RuntimeError("empty split sidecar after restore")
    sidecar = sidecar_lines[0].split()[0]
    if sidecar != committed_split_sha256:
        raise RuntimeError(
            f"split sidecar mismatch after restore: {sidecar} != {committed_split_sha256}"
        )

    for rel, digest in hashes.items():
        if rel in tracked:
            continue
        current = sha256_file(repo / rel)
        if current != digest:
            raise RuntimeError(f"ignored generated file changed during restore: {rel}")

    return {
        "backup_dir": str(backup_dir),
        "backup_manifest": str(sums_path),
        "head": head_after,
        "target_commit": target_commit,
        "split_sha256": split_sha256,
        "tracked_restored": list(tracked),
        "ignored_preserved": list(ignored),
        "file_hashes": hashes,
    }
