"""Offline Colab staging, verification, diagnostics, and reporting helpers for P25 tuning.

This module supports ``notebooks/tuning_p25_colab.ipynb`` without duplicating
unlearning algorithms or checkpoint persistence.  The Python runner
(``scripts/tune_p25_s0.py``) remains the sole writer of model checkpoints,
validation candidates, and aggregate manifests inside ``--persist-root``.
Derived reports and plots are written strictly to a separate ``reports/``
subdirectory outside runner-controlled checkpoints and tracked Git files.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forget_me.runtime_dependencies import RUNTIME_PACKAGES, verify_runtime_dependencies
from forget_me.utils.hashing import canonical_json_bytes, sha256_file

# Trusted Sprint 1 / Sprint 2 reference constants (public digests & sizes only).
TRUSTED_DATASET_BUNDLE_NAME = "forget_me_lfw_split_bundle_20261225.tar.gz"
TRUSTED_DATASET_BUNDLE_SHA256 = (
    "ca2f0c1f4b5a4ff238f1c7f98220febbf6a5fa79183da5e7217a0d6abfbd7f6a"
)
TRUSTED_NAME_MAP_SHA256 = (
    "c675cd938be32e19895e54c92b6d76105815b4ac9b951b2aad8044d6fd01be17"
)
TRUSTED_BASELINE_COMMIT = "d9d5cd6f939eacec045f65c4749ea3457ffdfb76"
TRUSTED_SPLIT_SHA256 = (
    "2659185d412d8868c239ea98246c35c8ecdcd72d9158b220ceac44d7becd3955"
)
TRUSTED_ORIGINAL_REP_A_SHA256 = (
    "a5a542a0d71c063cca8c72c0bced30c75f21ced479c057bf9c4c45ea5dadce23"
)
TRUSTED_ORIGINAL_REP_A_SIZE = 44_905_739
TRUSTED_RETRAIN_P25_SHA256 = (
    "62dcfffa7c1d832a99d4fa249bf1a535b478a792961b881983934287ea322473"
)
TRUSTED_RETRAIN_P25_SIZE = 44_903_691

# Shared runtime package list imported from forget_me.runtime_dependencies.
__all_runtime_packages__ = RUNTIME_PACKAGES

FORBIDDEN_TAR_EXTENSIONS = (".py", ".sh", ".ipynb", ".bat", ".ps1", ".exe")
TRUSTED_REPO_METADATA_FILES: tuple[str, ...] = (
    "data/manifests/images.csv.sha256",
    "data/splits/splits.json.sha256",
    "data/splits/targets.json",
    "data/duplicates/near_pairs_sha256.csv",
)
EXPECTED_TARGETS_ORDER = ["P25", "P21", "P24", "P05", "P58"]
EXPECTED_PARTITION_COUNTS = {"train": 1823, "val": 299, "probe": 299, "test": 602}

SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "mode",
    "session_status",
    "is_complete",
    "target_public_id",
    "seed",
    "method",
    "lr",
    "epoch",
    "target_rate",
    "reject_rate",
    "other_share",
    "macro_f1",
    "threshold",
    "score",
    "retention_drop",
    "passed_guard",
    "agreement",
    "median_max_confidence_r",
    "compute_seconds",
    "mask_seconds",
    "update_seconds",
    "validation_seconds",
    "persistence_seconds",
)


@dataclass(frozen=True)
class BaselineExpectation:
    role: str
    expected_sha256: str
    expected_size: int
    expected_classes: int
    expected_commit: str = TRUSTED_BASELINE_COMMIT
    expected_split_sha256: str = TRUSTED_SPLIT_SHA256
    expected_seed: int = 0
    expected_target: str = "P25"


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "core.longpaths=true", "-C", str(repo), *args], text=True
    ).strip()


def _read_sidecar_digest(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Empty SHA-256 sidecar: {path}")
    return lines[0].split()[0].strip().lower()


def activate_checkout_imports(repo_dir: Path) -> dict[str, str]:
    """Resolve ``repo_dir/src`` on ``sys.path`` and validate imported module origins.

    Guarantees that a fresh notebook kernel imports ``forget_me`` from the
    cloned reviewed checkout immediately after offline staging without relying
    on subprocess ``.pth`` activation.
    """
    src_dir = (Path(repo_dir).resolve() / "src").resolve()
    if not (src_dir / "forget_me" / "__init__.py").is_file():
        raise FileNotFoundError(f"Missing forget_me package under {src_dir}")

    src_str = str(src_dir)
    if src_str in sys.path:
        sys.path.remove(src_str)
    sys.path.insert(0, src_str)

    for mod_name in list(sys.modules):
        if mod_name == "forget_me" or mod_name.startswith("forget_me."):
            sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()

    pkg = importlib.import_module("forget_me")
    helper = importlib.import_module("forget_me.colab_tuning")
    pkg_file = Path(pkg.__file__).resolve()
    helper_file = Path(helper.__file__).resolve()
    if not pkg_file.is_relative_to(src_dir) or not helper_file.is_relative_to(src_dir):
        raise RuntimeError(
            f"Imported forget_me originated outside {src_dir}: {pkg_file}, {helper_file}"
        )
    return {
        "src_dir": str(src_dir),
        "forget_me_file": str(pkg_file),
        "colab_tuning_file": str(helper_file),
    }


def create_offline_git_bundle(
    repo_dir: Path,
    bundle_path: Path,
    *,
    rev: str = "HEAD",
    require_clean_source: bool = True,
) -> dict[str, Any]:
    """Create a self-contained offline Git bundle for a clean reviewed revision."""
    repo_dir = Path(repo_dir).resolve()
    bundle_path = Path(bundle_path).resolve()
    if bundle_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing bundle: {bundle_path}")

    if require_clean_source:
        status = _git(repo_dir, "status", "--porcelain")
        if status:
            raise RuntimeError(f"Refusing to bundle dirty repository:\n{status}")

    commit_sha = _git(repo_dir, "rev-parse", rev)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "-c", "core.longpaths=true", "-C", str(repo_dir), "bundle", "create",
         str(bundle_path), rev],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-c", "core.longpaths=true", "-C", str(repo_dir), "bundle", "verify",
         str(bundle_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    digest = sha256_file(bundle_path)
    sidecar = bundle_path.with_suffix(bundle_path.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {bundle_path.name}\n", encoding="utf-8", newline="\n")
    return {
        "bundle_path": str(bundle_path),
        "sidecar_path": str(sidecar),
        "commit_sha": commit_sha,
        "bundle_sha256": digest,
        "size_bytes": bundle_path.stat().st_size,
    }


def clone_from_offline_bundle(
    *,
    bundle_path: Path,
    expected_bundle_sha256: str,
    dest_dir: Path,
    expected_commit: str,
) -> dict[str, Any]:
    """Verify an offline Git bundle digest, clone locally, and assert clean detached HEAD."""
    bundle_path = Path(bundle_path).resolve()
    dest_dir = Path(dest_dir).resolve()
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Offline Git bundle not found: {bundle_path}")
    if dest_dir.exists():
        raise FileExistsError(f"Refusing to reuse existing clone directory: {dest_dir}")

    observed_bundle_sha = sha256_file(bundle_path)
    if observed_bundle_sha != expected_bundle_sha256.lower():
        raise ValueError(
            "Offline Git bundle SHA-256 mismatch: "
            f"observed={observed_bundle_sha} expected={expected_bundle_sha256}"
        )

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "-c", "core.longpaths=true", "clone", "--no-checkout",
         str(bundle_path), str(dest_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-c", "core.longpaths=true", "-C", str(dest_dir), "checkout", "--detach",
         expected_commit],
        check=True,
        capture_output=True,
        text=True,
    )
    head = _git(dest_dir, "rev-parse", "HEAD")
    if head != expected_commit:
        raise RuntimeError(f"Checked out HEAD {head} != expected {expected_commit}")
    status = _git(dest_dir, "status", "--porcelain")
    if status:
        raise RuntimeError(f"Fresh offline clone is not clean:\n{status}")

    return {
        "repo_dir": str(dest_dir),
        "bundle_sha256": observed_bundle_sha,
        "head": head,
        "git_clean": True,
    }


def inspect_and_extract_tar_gz(
    archive_path: Path,
    expected_sha256: str,
    extract_dir: Path,
) -> dict[str, Any]:
    """Verify SHA-256 and member safety before extracting a tar.gz archive."""
    archive_path = Path(archive_path).resolve()
    extract_dir = Path(extract_dir).resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {archive_path}")
    if extract_dir.exists():
        raise FileExistsError(f"Refusing to extract into existing directory: {extract_dir}")

    observed_sha = sha256_file(archive_path)
    if observed_sha != expected_sha256.lower():
        raise ValueError(
            f"Dataset archive SHA-256 mismatch: observed={observed_sha} expected={expected_sha256}"
        )

    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            name = member.name
            if (
                name.startswith("/")
                or name.startswith("\\")
                or ".." in pathlib.PurePosixPath(name).parts
            ):
                raise ValueError(f"Unsafe tar member path rejected: {name!r}")
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Unsafe tar member type rejected: {name!r}")
            if name.lower().endswith(FORBIDDEN_TAR_EXTENSIONS):
                raise ValueError(f"Executable or script member rejected: {name!r}")
            target = (extract_dir / name).resolve()
            if target != extract_dir and not target.is_relative_to(extract_dir):
                raise ValueError(f"Tar member escapes destination: {name!r}")

        extract_dir.mkdir(parents=True, exist_ok=False)
        tf.extractall(extract_dir, filter="data")

    return {
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": observed_sha,
        "member_count": len(members),
        "extract_dir": str(extract_dir),
    }


def stage_verified_dataset(
    *,
    repo_dir: Path,
    archive_path: Path,
    scratch_extract_dir: Path,
    expected_archive_sha256: str = TRUSTED_DATASET_BUNDLE_SHA256,
    expected_name_map_sha256: str = TRUSTED_NAME_MAP_SHA256,
    check_full_counts: bool = True,
) -> dict[str, Any]:
    """Verify dataset archive against trusted repo sidecars and stage into repo_dir/data."""
    repo_dir = Path(repo_dir).resolve()
    trusted_before = {
        rel: sha256_file(repo_dir / rel)
        for rel in TRUSTED_REPO_METADATA_FILES
        if (repo_dir / rel).is_file()
    }

    extract_info = inspect_and_extract_tar_gz(
        archive_path=archive_path,
        expected_sha256=expected_archive_sha256,
        extract_dir=scratch_extract_dir,
    )
    extracted = Path(extract_info["extract_dir"])

    trusted_manifest_sha = _read_sidecar_digest(repo_dir / "data/manifests/images.csv.sha256")
    trusted_splits_sha = _read_sidecar_digest(repo_dir / "data/splits/splits.json.sha256")

    obs_manifest_sha = sha256_file(extracted / "data/manifests/images.csv")
    obs_splits_sha = sha256_file(extracted / "data/splits/splits.json")
    obs_name_map_sha = sha256_file(extracted / "data/splits/name_map.json")

    if obs_manifest_sha != trusted_manifest_sha:
        raise ValueError(
            f"images.csv SHA-256 mismatch: observed={obs_manifest_sha} "
            f"expected={trusted_manifest_sha}"
        )
    if obs_splits_sha != trusted_splits_sha:
        raise ValueError(
            f"splits.json SHA-256 mismatch: observed={obs_splits_sha} expected={trusted_splits_sha}"
        )
    if obs_name_map_sha != expected_name_map_sha256.lower():
        raise ValueError(
            f"name_map.json SHA-256 mismatch: observed={obs_name_map_sha} "
            f"expected={expected_name_map_sha256}"
        )

    name_map = json.loads((extracted / "data/splits/name_map.json").read_text(encoding="utf-8"))
    splits_doc = json.loads((extracted / "data/splits/splits.json").read_text(encoding="utf-8"))
    targets_doc = json.loads((repo_dir / "data/splits/targets.json").read_text(encoding="utf-8"))

    if "P25" not in name_map or int(name_map["P25"]["class_index"]) != 25:
        raise ValueError("name_map.json failed P25 -> class_index 25 check")

    partition_counts: dict[str, int] = {}
    for sample in splits_doc["samples"]:
        part = sample["partition"]
        partition_counts[part] = partition_counts.get(part, 0) + 1

    if check_full_counts:
        if len(splits_doc["classes"]) != 62 or len(name_map) != 62:
            raise ValueError(f"Expected 62 classes, got {len(splits_doc['classes'])}")
        if partition_counts != EXPECTED_PARTITION_COUNTS:
            raise ValueError(
                f"Partition count mismatch: observed={partition_counts} "
                f"expected={EXPECTED_PARTITION_COUNTS}"
            )
        if targets_doc.get("target_public_ids") != EXPECTED_TARGETS_ORDER:
            raise ValueError(
                f"Ordered targets mismatch: {targets_doc.get('target_public_ids')}"
            )

    near_csv_present = (extracted / "data/duplicates/near.csv").is_file()
    if near_csv_present and (repo_dir / "data/duplicates/near.csv.sha256").is_file():
        trusted_near_sha = _read_sidecar_digest(repo_dir / "data/duplicates/near.csv.sha256")
        obs_near_sha = sha256_file(extracted / "data/duplicates/near.csv")
        if obs_near_sha != trusted_near_sha:
            raise ValueError(
                f"near.csv SHA-256 mismatch: observed={obs_near_sha} expected={trusted_near_sha}"
            )

    raw_dst = repo_dir / "data/raw/lfw_home/lfw_funneled"
    raw_src = extracted / "data/raw/lfw_home/lfw_funneled"
    if raw_dst.exists() or raw_dst.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing raw data path: {raw_dst}")
    raw_dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(raw_src, raw_dst, target_is_directory=True)
    except OSError:
        shutil.copytree(raw_src, raw_dst)

    (repo_dir / "data/manifests").mkdir(parents=True, exist_ok=True)
    (repo_dir / "data/splits").mkdir(parents=True, exist_ok=True)
    shutil.copy2(extracted / "data/manifests/images.csv", repo_dir / "data/manifests/images.csv")
    shutil.copy2(extracted / "data/splits/splits.json", repo_dir / "data/splits/splits.json")
    shutil.copy2(extracted / "data/splits/name_map.json", repo_dir / "data/splits/name_map.json")
    if near_csv_present:
        (repo_dir / "data/duplicates").mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            extracted / "data/duplicates/near.csv",
            repo_dir / "data/duplicates/near.csv",
        )

    for rel, before_sha in trusted_before.items():
        after_sha = sha256_file(repo_dir / rel)
        if after_sha != before_sha:
            raise RuntimeError(f"Trusted repository file mutated during staging: {rel}")

    return {
        "archive_sha256": extract_info["archive_sha256"],
        "archive_size_bytes": extract_info["archive_size_bytes"],
        "member_count": extract_info["member_count"],
        "manifest_sha256": obs_manifest_sha,
        "splits_sha256": obs_splits_sha,
        "name_map_sha256": obs_name_map_sha,
        "near_csv_present": near_csv_present,
        "duplicate_source": "near.csv" if near_csv_present else "near_pairs_sha256.csv",
        "num_classes": len(splits_doc["classes"]),
        "num_samples": len(splits_doc["samples"]),
        "partition_counts": partition_counts,
        "p25_class_index": 25,
        "trusted_metadata_preserved": True,
    }


def verify_and_stage_baseline_checkpoint(
    *,
    source_run_dir: Path,
    dest_run_dir: Path,
    expectation: BaselineExpectation,
) -> dict[str, Any]:
    """Verify loose baseline run files before copying to runtime storage."""
    source_run_dir = Path(source_run_dir).resolve()
    dest_run_dir = Path(dest_run_dir).resolve()
    if dest_run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing staged run dir: {dest_run_dir}")

    required = ("model.pt", "meta.json", "config.yaml", "val_metrics.json")
    missing = [name for name in required if not (source_run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing baseline files in {source_run_dir.name}: {missing}")

    src_pt = source_run_dir / "model.pt"
    obs_size = src_pt.stat().st_size
    if obs_size != expectation.expected_size:
        raise ValueError(
            f"{expectation.role} model.pt size mismatch: "
            f"observed={obs_size} expected={expectation.expected_size}"
        )
    obs_sha = sha256_file(src_pt)
    if obs_sha != expectation.expected_sha256.lower():
        raise ValueError(
            f"{expectation.role} model.pt SHA-256 mismatch: "
            f"observed={obs_sha} expected={expectation.expected_sha256}"
        )

    meta = json.loads((source_run_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("output_checkpoint") != obs_sha:
        raise ValueError(f"{expectation.role} meta.output_checkpoint does not match model.pt")
    if meta.get("commit_sha") != expectation.expected_commit:
        raise ValueError(
            f"{expectation.role} commit_sha mismatch: {meta.get('commit_sha')} != "
            f"{expectation.expected_commit}"
        )
    if meta.get("git_clean") is not True or meta.get("git_dirty") is not False:
        raise ValueError(f"{expectation.role} baseline provenance is not clean")
    if meta.get("status") != "complete":
        raise ValueError(f"{expectation.role} baseline status is {meta.get('status')!r}")
    if meta.get("seed") != expectation.expected_seed:
        raise ValueError(f"{expectation.role} seed mismatch: {meta.get('seed')}")
    if meta.get("target_public_id") != expectation.expected_target:
        raise ValueError(f"{expectation.role} target mismatch: {meta.get('target_public_id')}")
    if meta.get("num_classes") != expectation.expected_classes:
        raise ValueError(
            f"{expectation.role} num_classes mismatch: "
            f"{meta.get('num_classes')} != {expectation.expected_classes}"
        )
    if meta.get("split_sha256") != expectation.expected_split_sha256:
        raise ValueError(f"{expectation.role} split_sha256 mismatch")

    dest_run_dir.mkdir(parents=True, exist_ok=False)
    for name in required:
        shutil.copy2(source_run_dir / name, dest_run_dir / name)

    staged_pt = dest_run_dir / "model.pt"
    if sha256_file(staged_pt) != obs_sha:
        raise RuntimeError(f"Staged copy hash verification failed for {expectation.role}")

    return {
        "role": expectation.role,
        "staged_checkpoint": str(staged_pt),
        "model_sha256": obs_sha,
        "size_bytes": obs_size,
        "commit_sha": meta["commit_sha"],
        "num_classes": meta["num_classes"],
        "seed": meta["seed"],
        "target_public_id": meta["target_public_id"],
        "split_sha256": meta["split_sha256"],
    }


def preflight_writable_session(
    *,
    persist_root: Path,
    readonly_input_roots: tuple[Path, ...] = (),
    min_free_gib: float = 2.0,
    allow_resume: bool = False,
) -> dict[str, Any]:
    """Verify writable persistent storage, free space, isolation, and read-back."""
    persist_root = Path(persist_root).resolve()
    for ro_root in readonly_input_roots:
        ro_resolved = Path(ro_root).resolve()
        if persist_root == ro_resolved or persist_root.is_relative_to(ro_resolved):
            raise ValueError(
                f"Persistent output directory cannot overlap read-only input root: {persist_root}"
            )

    if persist_root.exists() and any(persist_root.iterdir()) and not allow_resume:
        raise FileExistsError(
            f"Refusing to reuse non-empty persistent session without --resume: {persist_root}"
        )

    persist_root.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(persist_root)
    free_gib = usage.free / (1024**3)
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Insufficient free space at persistent root: {free_gib:.2f} GiB < {min_free_gib} GiB"
        )

    probe_name = f".preflight_probe_{uuid.uuid4().hex[:12]}.tmp"
    probe_path = persist_root / probe_name
    payload = f"forget-me-preflight:{datetime.now(UTC).isoformat()}:{uuid.uuid4().hex}\n".encode()
    expected_sha = hashlib.sha256(payload).hexdigest()
    try:
        probe_path.write_bytes(payload)
        read_back = probe_path.read_bytes()
        observed_sha = hashlib.sha256(read_back).hexdigest()
        if observed_sha != expected_sha:
            raise RuntimeError("Persistent storage read-back digest mismatch")
    finally:
        if probe_path.exists():
            probe_path.unlink()

    return {
        "persist_root": str(persist_root),
        "free_gib": round(free_gib, 3),
        "readback_verified": True,
        "allow_resume": allow_resume,
        "probe_cleaned": not probe_path.exists(),
    }


def collect_environment_diagnostics(
    *,
    requirements_path: Path | None = None,
    strict_dependency_check: bool = True,
) -> dict[str, Any]:
    """Inspect Python, torch, torchvision, CUDA, cuDNN, GPU, and shared 6-package pins.

    Delegates dependency verification directly to
    ``forget_me.runtime_dependencies.verify_runtime_dependencies`` with zero
    notebook-only overrides.
    """
    cublas_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    cuda_info: dict[str, Any] = {
        "torch_version": None,
        "torchvision_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "cudnn_version": None,
        "gpu_name": None,
        "gpu_capability": None,
        "gpu_total_memory_gib": None,
    }
    try:
        import torch

        cuda_info["torch_version"] = str(torch.__version__)
        cuda_info["cuda_version"] = torch.version.cuda
        cuda_info["cudnn_version"] = torch.backends.cudnn.version()
        cuda_info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cuda_info["gpu_name"] = torch.cuda.get_device_name(0)
            cuda_info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
            cuda_info["gpu_total_memory_gib"] = round(props.total_memory / (1024**3), 2)
    except ImportError:
        pass

    try:
        import torchvision

        cuda_info["torchvision_version"] = str(torchvision.__version__)
    except ImportError:
        pass

    dep_result: dict[str, Any] = {}
    if requirements_path is not None and Path(requirements_path).is_file():
        dep_result = verify_runtime_dependencies(
            Path(requirements_path),
            strict=strict_dependency_check,
        )

    return {
        "python_version": sys.version.split()[0],
        "cublas_workspace_config": cublas_cfg,
        **cuda_info,
        "dependency_checker": "forget_me.runtime_dependencies.verify_runtime_dependencies",
        "dependency_check": dep_result,
    }


def build_runner_command(
    *,
    python_executable: str,
    script_path: Path,
    original_checkpoint: Path,
    retrain_checkpoint: Path,
    out_dir: Path,
    persist_root: Path,
    expected_commit: str,
    mode: str = "smoke",
    resume: bool = False,
    target: str = "P25",
    seed: int = 0,
    confirm_smoke: bool = False,
    confirm_official: bool = False,
) -> list[str]:
    """Build the shared Sprint 2 CLI invocation with explicit execution gates."""
    if target != "P25" or seed != 0:
        raise ValueError("Phase 2 / Sprint 2 pilot is restricted to target P25 and seed 0")
    if mode == "smoke":
        if not confirm_smoke:
            raise RuntimeError("Smoke execution requires explicit confirm_smoke=True gate")
    elif mode == "official":
        if not confirm_official:
            raise RuntimeError("Official tuning requires explicit confirm_official=True gate")
    else:
        raise ValueError(f"Unsupported runner mode {mode!r}; expected 'smoke' or 'official'")

    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"Runtime --out directory must be fresh even when resuming: {out_path}"
        )

    cmd = [
        python_executable,
        str(script_path),
        "--target",
        target,
        "--seed",
        str(seed),
        "--original",
        str(original_checkpoint),
        "--retrain",
        str(retrain_checkpoint),
        "--out",
        str(out_path),
        "--mode",
        mode,
        "--persist-root",
        str(persist_root),
        "--expected-commit",
        expected_commit,
    ]
    if resume:
        cmd.append("--resume")
    return cmd


def _verify_session_integrity(session_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify manifest, aggregate candidates, reference, and selection digests."""
    manifest_path = session_dir / "run_manifest.json"
    candidates_path = session_dir / "candidates.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing run_manifest.json in {session_dir}")
    if not candidates_path.is_file():
        raise FileNotFoundError(f"Missing candidates.jsonl in {session_dir}")

    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_manifest, dict):
        raise ValueError("Corrupt run_manifest.json: expected JSON object")

    manifest = dict(raw_manifest)
    manifest_digest = manifest.pop("manifest_sha256", None)
    if manifest_digest is not None:
        computed = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
        if manifest_digest != computed:
            raise ValueError(
                f"Corrupt run_manifest.json: manifest_sha256 mismatch "
                f"(recorded={manifest_digest}, computed={computed})"
            )

    expected_cand_sha = manifest.get("candidates_sha256")
    if expected_cand_sha is not None:
        actual_cand_sha = sha256_file(candidates_path)
        if actual_cand_sha != expected_cand_sha:
            raise ValueError(
                f"Corrupt candidates.jsonl: SHA-256 mismatch "
                f"(recorded={expected_cand_sha}, actual={actual_cand_sha})"
            )

    expected_ref_sha = manifest.get("reference_sha256")
    reference_path = session_dir / "reference.json"
    if expected_ref_sha is not None:
        if not reference_path.is_file() or sha256_file(reference_path) != expected_ref_sha:
            raise ValueError("Missing or corrupt reference.json")

    candidates = [
        json.loads(line)
        for line in candidates_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    recorded_count = manifest.get("candidate_count")
    if recorded_count is not None and int(recorded_count) != len(candidates):
        raise ValueError(
            f"Aggregate count mismatch: manifest={recorded_count} vs rows={len(candidates)}"
        )

    mode = str(manifest.get("mode", "unknown")).lower()
    selection_path = session_dir / "selection.json"
    if mode == "smoke" and selection_path.is_file():
        raise ValueError("Smoke sessions must not emit selection.json")
    expected_sel_sha = manifest.get("selection_sha256")
    if expected_sel_sha is not None:
        if not selection_path.is_file() or sha256_file(selection_path) != expected_sel_sha:
            raise ValueError("Missing or corrupt selection.json")

    return manifest, candidates


def _extract_timing_lookup(
    manifest: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, float, int], dict[str, Any]]]:
    """Map checkpoint_path and (method, lr, epoch) -> timing metrics from completed runs."""
    by_path: dict[str, dict[str, Any]] = {}
    by_key: dict[tuple[str, float, int], dict[str, Any]] = {}
    configs = manifest.get("configs", {})
    for run in manifest.get("runs", []):
        run_name = run.get("run_name")
        cfg = configs.get(run_name, {})
        method = cfg.get("method")
        lr = cfg.get("lr")
        checkpoints = run.get("checkpoints") or {}
        for ep_str, pair in (run.get("records") or {}).items():
            timing = pair.get("timing") or {}
            entry = {
                "compute_seconds": timing.get("compute_seconds"),
                "mask_seconds": timing.get("mask_seconds"),
                "update_seconds": timing.get("update_seconds"),
                "validation_seconds": pair.get("validation_seconds"),
                "persistence_seconds": pair.get("persistence_seconds"),
            }
            rel_ckpt = checkpoints.get(str(ep_str))
            if rel_ckpt:
                by_path[str(rel_ckpt)] = entry
            if method is not None and lr is not None:
                by_key[(str(method), float(lr), int(ep_str))] = entry
    return by_path, by_key


def load_validation_summary(session_dir: Path) -> dict[str, Any]:
    """Verify aggregate integrity and load a clearly labelled validation summary."""
    session_dir = Path(session_dir).resolve()
    manifest, candidates = _verify_session_integrity(session_dir)

    mode = str(manifest.get("mode", "unknown")).lower()
    is_smoke = mode == "smoke"
    session_status = str(manifest.get("status", "unknown")).lower()
    expected_trials = (
        3 if is_smoke else (9 if mode == "official" else len(manifest.get("configs", {})))
    )
    completed_runs = manifest.get("runs", [])
    completed_trials = len(completed_runs)
    is_complete = session_status == "complete" and (
        expected_trials == 0 or completed_trials == expected_trials
    )

    reference_path = session_dir / "reference.json"
    selection_path = session_dir / "selection.json"
    reference = (
        json.loads(reference_path.read_text(encoding="utf-8"))
        if reference_path.is_file()
        else None
    )
    selection = (
        json.loads(selection_path.read_text(encoding="utf-8"))
        if selection_path.is_file()
        else None
    )

    completeness_tag = (
        f"COMPLETE ({completed_trials}/{expected_trials} trials)"
        if is_complete
        else f"INCOMPLETE / {session_status.upper()} ({completed_trials}/{expected_trials} trials)"
    )
    if is_smoke:
        label = (
            f"SMOKE DATA — ORCHESTRATION ONLY (NO METHOD RANKING, NOT TEST) | {completeness_tag}"
        )
    elif mode == "official":
        label = f"OFFICIAL VALIDATION ONLY (NOT FINAL TEST EVALUATION) | {completeness_tag}"
    else:
        label = f"VALIDATION ONLY ({mode!r}) | {completeness_tag}"

    by_path, by_key = _extract_timing_lookup(manifest)
    rows: list[dict[str, Any]] = []
    for c in candidates:
        t = by_path.get(str(c.get("checkpoint_path", ""))) or by_key.get(
            (str(c["method"]), float(c["lr"]), int(c["epoch"])), {}
        )
        rows.append(
            {
                "mode": mode,
                "session_status": session_status,
                "is_complete": is_complete,
                "target_public_id": manifest.get("target_public_id"),
                "seed": manifest.get("seed"),
                "method": c["method"],
                "lr": float(c["lr"]),
                "epoch": int(c["epoch"]),
                "target_rate": float(c["target_rate"]),
                "reject_rate": float(c["reject_rate"]),
                "other_share": float(c["other_share"]),
                "macro_f1": float(c["macro_f1"]),
                "threshold": float(c["threshold"]),
                "score": float(c["score"]),
                "retention_drop": float(c["retention_drop"]),
                "passed_guard": bool(c["passed_guard"]),
                "agreement": float(c["agreement"]),
                "median_max_confidence_r": float(c["median_max_confidence_r"]),
                "compute_seconds": t.get("compute_seconds"),
                "mask_seconds": t.get("mask_seconds"),
                "update_seconds": t.get("update_seconds"),
                "validation_seconds": t.get("validation_seconds"),
                "persistence_seconds": t.get("persistence_seconds"),
            }
        )

    return {
        "label": label,
        "mode": mode,
        "session_status": session_status,
        "is_complete": is_complete,
        "completed_trials": completed_trials,
        "expected_trials": expected_trials,
        "is_smoke": is_smoke,
        "target_public_id": manifest.get("target_public_id"),
        "seed": manifest.get("seed"),
        "candidate_count": len(rows),
        "reference": reference,
        "selection": selection,
        "events": manifest.get("events", []),
        "runs": completed_runs,
        "configs": manifest.get("configs", {}),
        "rows": rows,
    }


def format_validation_summary(summary: dict[str, Any]) -> str:
    """Render a compact, plain-text validation summary table for notebook display."""
    lines = [
        f"=== {summary['label']} ===",
        (
            f"mode={summary['mode']} | status={summary['session_status']} | "
            f"trials={summary['completed_trials']}/{summary['expected_trials']} | "
            f"target={summary['target_public_id']} | seed={summary['seed']} | "
            f"candidates={summary['candidate_count']}"
        ),
        (
            "method       | lr     | ep | target_rate | reject_rate | other  "
            "| macro_f1 | drop    | guard"
        ),
        "-" * 96,
    ]
    for row in summary["rows"]:
        lines.append(
            f"{row['method']:<12} | {row['lr']:<6g} | {row['epoch']:>2} | "
            f"{row['target_rate']:>11.4f} | {row['reject_rate']:>11.4f} | "
            f"{row['other_share']:>6.4f} | {row['macro_f1']:>8.4f} | "
            f"{row['retention_drop']:>7.4f} | {row['passed_guard']}"
        )
    if summary.get("selection") is not None and not summary["is_smoke"]:
        ft = summary["selection"].get("finetuning", {})
        sh = summary["selection"].get("shared_rl_salun", {})
        lines.append("-" * 96)
        lines.append(
            f"Selected FT: lr={ft.get('lr')}, ep={ft.get('epoch')} | "
            f"Selected Shared RL/SalUn: pair={sh.get('pair')}, eligible={sh.get('eligible')}"
        )
    return "\n".join(lines)


def _redact_event(entry: dict[str, Any]) -> dict[str, Any]:
    redacted: dict[str, Any] = {}
    for k, v in entry.items():
        if isinstance(v, str) and (
            "drive.google.com" in v or "@" in v or "/content/drive" in v or ":\\" in v
        ):
            redacted[k] = "<redacted>"
        else:
            redacted[k] = v
    return redacted


def _trial_timings(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract per-trial compute, mask, and update timings from verified completed runs."""
    configs = summary.get("configs", {})
    items: list[dict[str, Any]] = []
    for run in summary.get("runs", []):
        name = run.get("run_name", "unknown")
        cfg = configs.get(name, {})
        timing = run.get("timing") or {}
        if not timing and run.get("records"):
            last_ep = max(run["records"], key=lambda e: int(e))
            timing = run["records"][last_ep].get("timing") or {}
        items.append(
            {
                "run_name": name,
                "method": cfg.get("method", name.split("_lr")[0]),
                "lr": float(cfg.get("lr", 0.0)),
                "compute_seconds": float(timing.get("compute_seconds", 0.0)),
                "mask_seconds": float(timing.get("mask_seconds", 0.0)),
                "update_seconds": float(timing.get("update_seconds", 0.0)),
            }
        )
    return items


def generate_session_reports(
    *,
    session_dir: Path,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify session integrity and generate derived CSV, redacted events, and PNG plots.

    Writes strictly to ``reports_dir`` (default ``<session_dir>/reports``),
    never mutating runner-controlled checkpoints, manifests, or candidate files.
    Uses grouped bar charts for single-epoch smoke runs and learning curves
    across saved epochs for official validation runs.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    session_dir = Path(session_dir).resolve()
    summary = load_validation_summary(session_dir)

    out_reports = Path(reports_dir).resolve() if reports_dir else (session_dir / "reports")
    graphs_dir = out_reports / "graphs"
    screenshots_dir = out_reports / "screenshots"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    (screenshots_dir / "README.txt").write_text(
        "Optional redacted screenshots for this private session belong here (never commit).\n",
        encoding="utf-8",
    )

    # 1. validation_summary.csv
    csv_path = out_reports / "validation_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SUMMARY_CSV_COLUMNS))
        writer.writeheader()
        for row in summary["rows"]:
            writer.writerow({col: row.get(col) for col in SUMMARY_CSV_COLUMNS})

    # 2. Redacted events.jsonl
    events_path = out_reports / "events.jsonl"
    event_lines = [
        json.dumps(_redact_event(ev), sort_keys=True) for ev in summary.get("events", [])
    ]
    events_path.write_text(
        ("\n".join(event_lines) + "\n") if event_lines else "",
        encoding="utf-8",
    )

    rows = summary["rows"]
    ref = summary.get("reference") or {}
    is_smoke = summary["is_smoke"]
    subtitle = summary["label"]
    generated_graphs: list[str] = []

    def _save(fig, filename: str) -> None:
        path = graphs_dir / filename
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        generated_graphs.append(str(path))

    if rows:
        methods = sorted({r["method"] for r in rows})
        lrs = sorted({r["lr"] for r in rows})

        metric_specs = [
            ("target_rate", "Target Recognition Rate", "target_recognition_rate.png", "original"),
            ("macro_f1", "Retention Macro-F1", "retention_macro_f1.png", "retrain_and_guard"),
            ("reject_rate", "Rejection Rate", "rejection_rate.png", "retrain"),
            ("other_share", "Other-Identity Prediction Share", "other_identity_share.png", None),
        ]

        for key, ylabel, fname, ref_kind in metric_specs:
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            if is_smoke:
                vals = [
                    next((r[key] for r in rows if r["method"] == m), 0.0) for m in methods
                ]
                ax.bar(methods, vals, width=0.55)
                ax.set_xlabel("Method (Epoch 1, LR=0.001 — Smoke Only)")
            else:
                for m in methods:
                    for lr in lrs:
                        pts = sorted(
                            (r for r in rows if r["method"] == m and r["lr"] == lr),
                            key=lambda x: x["epoch"],
                        )
                        if pts:
                            ax.plot(
                                [p["epoch"] for p in pts],
                                [p[key] for p in pts],
                                marker="o",
                                label=f"{m} (lr={lr:g})",
                            )
                ax.set_xlabel("Saved Validation Epoch")
                ax.legend(fontsize=7, ncol=2)

            if ref_kind == "original" and "original" in ref:
                ax.axhline(
                    ref["original"].get("target_rate", 0.0),
                    linestyle="--",
                    color="gray",
                    label="Original ref",
                )
            elif ref_kind == "retrain" and "retrain" in ref:
                ax.axhline(
                    ref["retrain"].get("reject_rate", 0.0),
                    linestyle="--",
                    color="gray",
                    label="Retrain ref",
                )
            elif ref_kind == "retrain_and_guard":
                if "retrain" in ref:
                    ax.axhline(
                        ref["retrain"].get("macro_f1", 0.0),
                        linestyle="--",
                        color="green",
                        label="Retrain F1",
                    )
                if "original" in ref:
                    orig_f1 = ref["original"].get("macro_f1", 0.0)
                    ax.axhline(
                        orig_f1 - 0.05,
                        linestyle=":",
                        color="red",
                        label="Guard (Orig - 0.05)",
                    )
                if not is_smoke:
                    ax.legend(fontsize=7, ncol=2)
                else:
                    ax.legend(fontsize=8)

            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel}\n{subtitle}", fontsize=9)
            ax.grid(True, alpha=0.3)
            _save(fig, fname)

        # 5. Learning Rate Comparison (grouped bar at latest saved epoch per (method, lr))
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        x_idx = list(range(len(methods)))
        width = 0.8 / max(len(lrs), 1)
        for j, lr in enumerate(lrs):
            offsets = [x + (j - (len(lrs) - 1) / 2) * width for x in x_idx]
            tr_vals, f1_vals = [], []
            for m in methods:
                pts = [r for r in rows if r["method"] == m and r["lr"] == lr]
                latest = max(pts, key=lambda x: x["epoch"]) if pts else None
                tr_vals.append(latest["target_rate"] if latest else 0.0)
                f1_vals.append(latest["macro_f1"] if latest else 0.0)
            axes[0].bar(offsets, tr_vals, width=width, label=f"lr={lr:g}")
            axes[1].bar(offsets, f1_vals, width=width, label=f"lr={lr:g}")
        for ax, ttl in zip(
            axes,
            ("Target Rate (Latest Saved Epoch)", "Retention Macro-F1 (Latest Saved Epoch)"),
            strict=True,
        ):
            ax.set_xticks(x_idx)
            ax.set_xticklabels(methods)
            ax.set_title(ttl, fontsize=9)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        fig.suptitle(f"Learning Rate Comparison — {subtitle}", fontsize=9)
        _save(fig, "lr_comparison.png")

    # 6 & 7. Runtime Comparison and SalUn Mask Computation Time
    timings = _trial_timings(summary)
    if timings:
        labels = [f"{t['method']}\nlr={t['lr']:g}" for t in timings]
        updates = [t["update_seconds"] for t in timings]
        masks = [t["mask_seconds"] for t in timings]

        fig, ax = plt.subplots(figsize=(max(7.0, 1.1 * len(timings)), 4.5))
        ax.bar(labels, updates, label="Update compute (s)")
        ax.bar(labels, masks, bottom=updates, label="SalUn mask (s)")
        ax.set_ylabel("Synchronized Compute Time (s)")
        ax.set_title(f"Runtime Comparison (Excluding Staging/Validation)\n{subtitle}", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        _save(fig, "runtime_comparison.png")

        salun_timings = [t for t in timings if t["method"] == "salun"]
        if salun_timings:
            s_labels = [f"salun lr={t['lr']:g}" for t in salun_timings]
            s_masks = [t["mask_seconds"] for t in salun_timings]
            s_updates = [t["update_seconds"] for t in salun_timings]
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            ax.bar(s_labels, s_masks, label="Mask computation (s)")
            ax.bar(s_labels, s_updates, bottom=s_masks, label="Masked updates (s)")
            ax.set_ylabel("Seconds")
            ax.set_title(f"SalUn Mask vs Update Compute Time\n{subtitle}", fontsize=9)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            _save(fig, "salun_mask_time.png")

    return {
        "reports_dir": str(out_reports),
        "validation_summary_csv": str(csv_path),
        "events_jsonl": str(events_path),
        "graphs_dir": str(graphs_dir),
        "screenshots_dir": str(screenshots_dir),
        "generated_graphs": generated_graphs,
        "summary": summary,
    }
