"""Wiring and behavior checks for the Colab pilot backup/restore workflow."""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

import forget_me.colab_workflow as colab_workflow
from forget_me.colab_workflow import (
    IGNORED_GENERATED,
    TRACKED_GENERATED,
    backup_and_restore_generated,
)

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "pilot_colab.ipynb"
TARGET_COMMIT = "d9d5cd6f939eacec045f65c4749ea3457ffdfb76"


def _code() -> str:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "\n".join("".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code")


def _code_cells() -> list[tuple[int, str]]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [
        (index, "".join(cell["source"]))
        for index, cell in enumerate(nb["cells"], 1)
        if cell["cell_type"] == "code"
    ]


def _code_index(marker: str) -> int:
    for index, source in _code_cells():
        if marker in source:
            return index
    raise AssertionError(f"no code cell contains {marker!r}")


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _init_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    (repo / ".gitignore").write_text("\n".join(IGNORED_GENERATED) + "\n", encoding="utf-8")

    for rel in TRACKED_GENERATED + IGNORED_GENERATED:
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"committed {rel}\n", encoding="utf-8")

    split_hash = hashlib.sha256((repo / "data/splits/splits.json").read_bytes()).hexdigest()
    (repo / "data/splits/splits.json.sha256").write_text(
        f"{split_hash}  data/splits/splits.json\n", encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "base"], check=True)
    return repo, split_hash


def test_notebook_targets_exact_commit_and_clean_detached_checkout() -> None:
    src = _code()
    assert TARGET_COMMIT in src
    assert 'TARGET_COMMIT = "d9d5cd6f939eacec045f65c4749ea3457ffdfb76"' in src
    assert "590b3ae" not in src
    assert '"checkout", "--detach", TARGET_COMMIT' in src
    assert "assert commit == TARGET_COMMIT" in src
    assert 'assert status == ""' in src
    assert "git checkout BRANCH" not in src


def test_backup_restore_cell_is_between_split_and_training() -> None:
    split_index = _code_index("scripts/build_splits.py")
    backup_index = _code_index("backup_and_restore_generated")
    train_index = _code_index("scripts/train_original.py")
    verify_index = _code_index('meta["commit_sha"]')
    persist_index = _code_index("persisted backup")

    assert split_index < backup_index < train_index
    assert backup_index < verify_index
    assert train_index < verify_index
    assert train_index < persist_index


def test_notebook_unique_run_root_and_strict_metadata() -> None:
    src = _code()
    assert "RUN_ROOT" in src
    assert "assert not RUN_ROOT.exists()" in src
    assert "cuda_initialized_at_configure" in src
    assert "warn_only" in src
    assert "RUNS =" not in src
    assert "str(RUNS)" not in src
    assert "git checkout BRANCH" not in src


def test_notebook_target_contains_backup_helper() -> None:
    subprocess.run(
        ["git", "cat-file", "-e", f"{TARGET_COMMIT}:src/forget_me/colab_workflow.py"],
        check=True,
    )


def test_notebook_backup_paths_and_helper_wiring() -> None:
    assert set(TRACKED_GENERATED) == {
        "docs/DATA_AUDIT.md",
        "data/manifests/images.csv.sha256",
        "data/splits/targets.json",
        "data/splits/splits.json.sha256",
    }
    assert set(IGNORED_GENERATED) == {
        "data/manifests/images.csv",
        "data/splits/splits.json",
        "data/splits/name_map.json",
    }

    source = _code_index("backup_and_restore_generated")
    cell = dict(_code_cells())[source]
    assert "tracked=TRACKED_GENERATED" in cell
    assert "ignored=IGNORED_GENERATED" in cell
    assert "committed_split_sha256=committed" in cell
    assert "rebuilt_split_sha256=rebuilt" in cell
    assert "target_commit=TARGET_COMMIT" in cell
    assert "backup_dir=BACKUP" in cell

    helper = Path(colab_workflow.__file__).read_text(encoding="utf-8")
    assert '"restore"' in helper
    assert "--source=HEAD" in helper
    assert "--staged" in helper
    assert "--worktree" in helper
    assert "head_before != target_commit" in helper
    assert "worktree not clean after restoring" in helper
    assert "ignored split JSON does not match" in helper


def test_notebook_backup_cell_compiles_and_uses_targeted_restore() -> None:
    backup_cell = next(
        source for _, source in _code_cells() if "backup_and_restore_generated" in source
    )
    compile(backup_cell, str(NOTEBOOK), "exec")
    assert "assert not BACKUP.exists()" in backup_cell
    assert "assert not WORK.exists()" not in backup_cell
    assert "git reset --hard" not in _code()
    assert "git clean" not in _code()
    helper = Path(colab_workflow.__file__).read_text(encoding="utf-8")
    assert "git reset" not in helper
    assert "git clean" not in helper


def test_lfw_restore_cell_before_audit_and_verifies_bundle() -> None:
    restore_index = _code_index("BUNDLE_SHA256")
    audit_index = _code_index("scripts/audit_lfw.py")
    split_index = _code_index("scripts/build_splits.py")
    assert restore_index < audit_index < split_index
    restore = dict(_code_cells())[restore_index]
    assert "ca2f0c1f4b5a4ff238f1c7f98220febbf6a5fa79183da5e7217a0d6abfbd7f6a" in restore
    assert "8637e21f082fe283218899ccbd9358340939dec8c8a3055a87b49bea6f4ae78a" in restore
    assert "2659185d412d8868c239ea98246c35c8ecdcd72d9158b220ceac44d7becd3955" in restore
    assert "13_233" in restore
    assert "5_749" in restore
    assert "tarfile" in restore
    assert "RESTORE_STAGING" in restore
    assert "refusing to overwrite" in restore
    assert "ensure_drive_mounted()" in restore
    assert "git clean" not in restore
    assert "git reset --hard" not in restore
    compile(restore, str(NOTEBOOK), "exec")



def test_lfw_restore_helper_never_overwrites(tmp_path: Path) -> None:
    restore = next(
        source
        for _, source in _code_cells()
        if "BUNDLE_SHA256" in source
    )
    prefix = restore.split("assert not RESTORE_STAGING.exists()")[0]
    namespace = {
        "pathlib": pathlib,
        "hashlib": hashlib,
        "csv": csv,
        "shutil": shutil,
        "tarfile": tarfile,
        "IN_COLAB": False,
        "IN_KAGGLE": False,
        "RUN_ID": "test",
    }
    exec(compile(prefix, "<restore-helpers>", "exec"), namespace)
    restore_tree = namespace["restore_tree"]

    source = tmp_path / "source"
    dest = tmp_path / "dest"
    source.mkdir()
    (source / "a.txt").write_text("same", encoding="utf-8")

    copied, skipped = restore_tree(source, dest, "test")
    assert copied == 1 and skipped == 0
    assert (dest / "a.txt").read_text(encoding="utf-8") == "same"

    copied, skipped = restore_tree(source, dest, "test")
    assert copied == 0 and skipped == 1

    (dest / "a.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        restore_tree(source, dest, "test")

    (dest / "a.txt").write_text("same", encoding="utf-8")
    (dest / "extra.txt").write_text("extra", encoding="utf-8")
    with pytest.raises(RuntimeError, match="extra files"):
        restore_tree(source, dest, "test")


def test_lfw_audit_stable_fields_order_sidecar() -> None:
    audit = next(
        source for _, source in _code_cells() if "# AUDIT HELPERS END" in source
    )
    prefix = audit.split("# AUDIT HELPERS END")[0]
    namespace = {
        "pathlib": pathlib,
        "csv": csv,
        "hashlib": hashlib,
        "EXPECTED_IMAGES": 13_233,
        "EXPECTED_IDENTITIES": 5_749,
    }
    exec(compile(prefix, "<audit-helpers>", "exec"), namespace)
    verify = namespace["verify_regenerated_manifest"]

    restored = [
        {
            "relative_path": "b/x.jpg",
            "identity": "B",
            "sha256": "sha-b",
            "width": "10",
            "height": "20",
            "bytes": "100",
            "phash": "aaa",
        },
        {
            "relative_path": "a/x.jpg",
            "identity": "A",
            "sha256": "sha-a",
            "width": "30",
            "height": "40",
            "bytes": "300",
            "phash": "bbb",
        },
        {
            "relative_path": "c/x.jpg",
            "identity": "A",
            "sha256": "sha-c",
            "width": "50",
            "height": "60",
            "bytes": "500",
            "phash": "ccc",
        },
    ]

    # Reordered rows with identical data must pass.
    verify(
        restored,
        list(reversed(restored)),
        "manifest-sha",
        "manifest-sha",
        expected_images=3,
        expected_identities=2,
    )

    # The project does not explicitly treat phash as environment-dependent, so a
    # phash-only change is a mismatch.
    phash_changed = [dict(row) for row in restored]
    phash_changed[0]["phash"] = "different"
    with pytest.raises(AssertionError, match="phash"):
        verify(
            restored,
            phash_changed,
            "manifest-sha",
            "manifest-sha",
            expected_images=3,
            expected_identities=2,
        )

    # A stable-field mismatch must fail even when row order is identical.
    changed = [dict(row) for row in restored]
    changed[1]["sha256"] = "changed"
    with pytest.raises(AssertionError, match="stable field"):
        verify(
            restored,
            changed,
            "manifest-sha",
            "manifest-sha",
            expected_images=3,
            expected_identities=2,
        )

    # Missing and extra paths with the same row count must fail on the path set.
    missing_extra = [dict(restored[0]), dict(restored[1]), dict(restored[2])]
    missing_extra[2]["relative_path"] = "d/x.jpg"
    missing_extra[2]["sha256"] = "sha-d"
    missing_extra[2]["width"] = "70"
    missing_extra[2]["height"] = "80"
    missing_extra[2]["bytes"] = "700"
    missing_extra[2]["phash"] = "ddd"
    with pytest.raises(AssertionError, match="relative_path set"):
        verify(
            restored,
            missing_extra,
            "manifest-sha",
            "manifest-sha",
            expected_images=3,
            expected_identities=2,
        )

    # Duplicate paths must be rejected before building the maps.
    duplicate_restored = restored + [
        {
            "relative_path": "d/x.jpg",
            "identity": "C",
            "sha256": "sha-d",
            "width": "70",
            "height": "80",
            "bytes": "700",
            "phash": "ddd",
        }
    ]
    duplicate_regenerated = [dict(row) for row in duplicate_restored]
    duplicate_regenerated[1]["relative_path"] = "b/x.jpg"
    with pytest.raises(AssertionError, match="duplicate relative_path"):
        verify(
            duplicate_restored,
            duplicate_regenerated,
            "manifest-sha",
            "manifest-sha",
            expected_images=4,
            expected_identities=3,
        )

    # A bad sidecar must fail even when the manifest content matches.
    with pytest.raises(AssertionError, match="sidecar"):
        verify(
            restored,
            restored,
            "manifest-sha",
            "other-sidecar",
            expected_images=3,
            expected_identities=2,
        )

    # Row counts must be enforced.
    with pytest.raises(AssertionError, match="row count"):
        verify(
            restored,
            restored,
            "manifest-sha",
            "manifest-sha",
            expected_images=4,
            expected_identities=2,
        )


def test_lfw_audit_scope_and_split_strict_assertions() -> None:
    audit = next(
        source for _, source in _code_cells() if "# AUDIT HELPERS END" in source
    )
    restore = next(source for _, source in _code_cells() if "BUNDLE_SHA256" in source)
    split = next(
        source for _, source in _code_cells() if "scripts/build_splits.py" in source
    )

    snapshot = audit.index("restored_rows = read_manifest_rows(MANIFEST_PATH)")
    run = audit.index("subprocess.run([sys.executable")
    verify_call = audit.index("verify_regenerated_manifest(", run)
    assert snapshot < run < verify_call

    assert "EXPECTED_MANIFEST_SHA256" not in audit
    assert (
        "8637e21f082fe283218899ccbd9358340939dec8c8a3055a87b49bea6f4ae78a"
        not in audit
    )
    assert "manifest_sha == EXPECTED_MANIFEST_SHA256" not in audit
    assert "manifest_sidecar == EXPECTED_MANIFEST_SHA256" not in audit
    assert "EXPECTED_MANIFEST_SHA256" in restore
    assert (
        "8637e21f082fe283218899ccbd9358340939dec8c8a3055a87b49bea6f4ae78a"
        in restore
    )
    assert "print('regenerated manifest sha256:'" in audit
    assert "imagehash" in audit and "Pillow" in audit
    assert "expected_images: int = EXPECTED_IMAGES" in audit
    assert "expected_identities: int = EXPECTED_IDENTITIES" in audit
    assert "manifest_by_path" in audit
    assert "duplicate relative_path" in audit
    assert "relative_path set mismatch" in audit
    assert "stable field mismatch" in audit
    assert "phash" in audit
    assert "stable_manifest_signature" not in audit
    assert "restored_stable" not in audit
    assert "relative_path order/content mismatch" not in audit
    compile(audit, str(NOTEBOOK), "exec")
    compile(restore, str(NOTEBOOK), "exec")

    assert "EXPECTED_SPLIT_SHA256" in split
    assert "rebuilt == EXPECTED_SPLIT_SHA256" in split
    assert "['P25', 'P21', 'P24', 'P05', 'P58']" in split
    assert "'train': 1823" in split
    assert "'val': 299" in split
    assert "'probe': 299" in split
    assert "'test': 602" in split
    assert "len(splits_doc['samples']) == sum(expected_counts.values())" in split
    compile(split, str(NOTEBOOK), "exec")


def test_notebook_persists_backup_with_run_outputs() -> None:
    persist = dict(_code_cells())[_code_index("persisted backup")]
    assert "backup_dest" in persist
    assert "generated_reports_{RUN_ID}" in persist
    assert "str(BACKUP)" in persist
    assert "SHA256SUMS" in persist


def test_training_commands_keep_strict_guards() -> None:
    train = _code_index("scripts/train_original.py")
    cell = dict(_code_cells())[train]
    assert cell.count("--require-clean") == 3
    assert cell.count("--deterministic-mode") == 3
    assert "DETERMINISM_MODE" in cell
    assert 'DETERMINISM_MODE = "strict"' in _code()


def test_backup_helper_restores_tracked_and_preserves_ignored(tmp_path: Path) -> None:
    repo, split_hash = _init_repo(tmp_path)
    head = _git(repo, "rev-parse", "HEAD")

    for rel in TRACKED_GENERATED:
        (repo / rel).write_text(f"dirty tracked {rel}\n", encoding="utf-8")
    for rel in IGNORED_GENERATED:
        if rel != "data/splits/splits.json":
            (repo / rel).write_text(f"dirty ignored {rel}\n", encoding="utf-8")

    expected = {
        rel: hashlib.sha256((repo / rel).read_bytes()).hexdigest()
        for rel in TRACKED_GENERATED + IGNORED_GENERATED
    }
    backup = tmp_path / "backup"

    result = backup_and_restore_generated(
        repo=repo,
        backup_dir=backup,
        target_commit=head,
        committed_split_sha256=split_hash,
        rebuilt_split_sha256=split_hash,
    )

    assert result["head"] == head
    assert result["split_sha256"] == split_hash
    assert set(result["tracked_restored"]) == set(TRACKED_GENERATED)
    assert set(result["ignored_preserved"]) == set(IGNORED_GENERATED)

    for rel in TRACKED_GENERATED:
        assert (repo / rel).read_text(encoding="utf-8").rstrip("\n") == _git(
            repo, "show", f"HEAD:{rel}"
        )
    for rel in IGNORED_GENERATED:
        if rel == "data/splits/splits.json":
            assert hashlib.sha256((repo / rel).read_bytes()).hexdigest() == split_hash
        else:
            assert (repo / rel).read_text(encoding="utf-8") == f"dirty ignored {rel}\n"
    assert _git(repo, "status", "--porcelain") == ""

    sums = {}
    for line in (backup / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        sums[rel] = digest
    assert sums == expected
    assert len(sums) == 7

    metadata = json.loads((backup / "backup_metadata.json").read_text(encoding="utf-8"))
    assert metadata["files"] == expected
    assert metadata["committed_split_sha256"] == split_hash
    assert metadata["rebuilt_split_sha256"] == split_hash
    assert metadata["target_commit"] == head
    for rel, digest in expected.items():
        assert hashlib.sha256((backup / rel).read_bytes()).hexdigest() == digest


def test_backup_helper_restores_staged_and_worktree_changes(tmp_path: Path) -> None:
    repo, split_hash = _init_repo(tmp_path)
    head = _git(repo, "rev-parse", "HEAD")

    (repo / "docs/DATA_AUDIT.md").write_text("staged tracked\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "docs/DATA_AUDIT.md"], check=True)
    (repo / "data/splits/targets.json").write_text("unstaged tracked\n", encoding="utf-8")
    (repo / "data/manifests/images.csv").write_text("dirty ignored\n", encoding="utf-8")

    backup = tmp_path / "backup"
    result = backup_and_restore_generated(
        repo=repo,
        backup_dir=backup,
        target_commit=head,
        committed_split_sha256=split_hash,
        rebuilt_split_sha256=split_hash,
    )

    assert result["head"] == head
    assert _git(repo, "status", "--porcelain") == ""
    for rel in TRACKED_GENERATED:
        assert (repo / rel).read_text(encoding="utf-8").rstrip("\n") == _git(
            repo, "show", f"HEAD:{rel}"
        )
    assert (repo / "data/manifests/images.csv").read_text(encoding="utf-8") == "dirty ignored\n"


def test_backup_helper_refuses_split_mismatch(tmp_path: Path) -> None:
    repo, split_hash = _init_repo(tmp_path)
    (repo / "data/splits/splits.json").write_text("tampered split\n", encoding="utf-8")
    backup = tmp_path / "backup"

    with pytest.raises(RuntimeError, match="does not match the committed sidecar"):
        backup_and_restore_generated(
            repo=repo,
            backup_dir=backup,
            target_commit=_git(repo, "rev-parse", "HEAD"),
            committed_split_sha256=split_hash,
            rebuilt_split_sha256=split_hash,
        )
    assert not backup.exists()


def test_backup_helper_uses_head_sidecar_not_working_sidecar(tmp_path: Path) -> None:
    repo, _ = _init_repo(tmp_path)
    (repo / "data/splits/splits.json").write_text("tampered split\n", encoding="utf-8")
    tampered = hashlib.sha256((repo / "data/splits/splits.json").read_bytes()).hexdigest()
    (repo / "data/splits/splits.json.sha256").write_text(
        f"{tampered}  data/splits/splits.json\n", encoding="utf-8"
    )
    backup = tmp_path / "backup"

    with pytest.raises(RuntimeError, match="does not match HEAD"):
        backup_and_restore_generated(
            repo=repo,
            backup_dir=backup,
            target_commit=_git(repo, "rev-parse", "HEAD"),
            committed_split_sha256=tampered,
            rebuilt_split_sha256=tampered,
        )
    assert not backup.exists()


def test_backup_helper_refuses_wrong_head(tmp_path: Path) -> None:
    repo, split_hash = _init_repo(tmp_path)
    old_head = _git(repo, "rev-parse", "HEAD")
    (repo / "other.txt").write_text("new commit\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "other.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "other"], check=True)
    backup = tmp_path / "backup"

    with pytest.raises(RuntimeError, match="!= target"):
        backup_and_restore_generated(
            repo=repo,
            backup_dir=backup,
            target_commit=old_head,
            committed_split_sha256=split_hash,
            rebuilt_split_sha256=split_hash,
        )
    assert not backup.exists()


def test_backup_helper_rejects_backup_inside_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    with pytest.raises(ValueError, match="outside the repository"):
        backup_and_restore_generated(
            repo=repo,
            backup_dir=repo / "backup",
            target_commit="0" * 40,
            committed_split_sha256="0" * 64,
            rebuilt_split_sha256="0" * 64,
        )
