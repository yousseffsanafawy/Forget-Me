"""CPU fixture, offline staging, fresh-kernel, and Results & Logs tests."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from forget_me.colab_tuning import (
    BaselineExpectation,
    build_runner_command,
    clone_from_offline_bundle,
    collect_environment_diagnostics,
    create_offline_git_bundle,
    format_validation_summary,
    generate_session_reports,
    inspect_and_extract_tar_gz,
    load_validation_summary,
    preflight_writable_session,
    stage_verified_dataset,
    verify_and_stage_baseline_checkpoint,
)
from forget_me.utils.hashing import canonical_json_bytes, sha256_file

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "tuning_p25_colab.ipynb"


def _nb_code_cells() -> list[tuple[int, str]]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [
        (idx, "".join(cell["source"]))
        for idx, cell in enumerate(nb["cells"])
        if cell["cell_type"] == "code"
    ]


def _nb_all_text() -> str:
    return NOTEBOOK.read_text(encoding="utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _init_clean_repo(repo: Path, extra_files: dict[str, str] | None = None) -> str:
    repo.mkdir(parents=True)
    subprocess.run(["git", "-c", "core.longpaths=true", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "ci@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "CI"], check=True)
    (repo / "README.md").write_text("# Synthetic repo\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "marker.txt").write_text("reviewed\n", encoding="utf-8")
    for rel, text in (extra_files or {}).items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "initial"], check=True)
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def _make_tar_gz(dest: Path, files: dict[str, bytes]) -> str:
    with tarfile.open(dest, "w:gz") as tf:
        for rel, content in files.items():
            info = tarfile.TarInfo(name=rel)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def _build_synthetic_session(
    session_dir: Path,
    *,
    mode: str = "smoke",
    status: str = "complete",
    completed_methods: tuple[str, ...] = ("fine_tuning", "rl", "salun"),
    lrs: tuple[float, ...] = (0.001,),
    epochs: tuple[int, ...] = (1,),
    include_selection: bool = False,
) -> Path:
    session_dir.mkdir(parents=True, exist_ok=True)
    reference = {
        "target_public_id": "P25",
        "target_index": 25,
        "seed": 0,
        "original": {"macro_f1": 0.87, "reject_rate": 0.05, "target_rate": 0.90, "threshold": 0.6},
        "retrain": {"macro_f1": 0.89, "reject_rate": 0.12, "target_rate": 0.0, "threshold": 0.58},
    }
    ref_path = session_dir / "reference.json"
    ref_path.write_text(json.dumps(reference, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    configs: dict[str, dict] = {}
    all_methods = ("fine_tuning", "rl", "salun")
    all_lrs = (0.001,) if mode == "smoke" else (0.001, 0.003, 0.01)
    all_epochs = [1] if mode == "smoke" else [1, 3, 5, 10]
    ep_total = 1 if mode == "smoke" else 10
    for m in all_methods:
        for lr in all_lrs:
            rname = f"{m}_lr{lr:g}_ep{ep_total}"
            configs[rname] = {
                "method": m,
                "lr": lr,
                "epochs": ep_total,
                "checkpoint_epochs": all_epochs,
            }

    candidates = []
    runs = []
    events = [
        {"utc": "2026-12-26T18:00:00+00:00", "event": "prepared", "note": "clean"},
        {
            "utc": "2026-12-26T18:00:01+00:00",
            "event": "private_leak_test",
            "path": "/content/drive/MyDrive/secret",
        },
    ]
    for m_idx, m in enumerate(completed_methods):
        for lr_idx, lr in enumerate(lrs):
            rname = f"{m}_lr{lr:g}_ep{ep_total}"
            records = {}
            mask_s = 1.25 if m == "salun" else 0.0
            update_s = 3.5 + 0.5 * m_idx + 0.2 * lr_idx
            for ep in epochs:
                c = {
                    "method": m,
                    "lr": lr,
                    "epoch": ep,
                    "checkpoint_path": f"runs/{rname}/attempt_0001/checkpoints/epoch_{ep:02d}.pt",
                    "target_rate": max(0.0, 0.6 - 0.05 * ep - 0.05 * m_idx),
                    "reject_rate": min(1.0, 0.10 + 0.03 * ep),
                    "other_share": 0.25,
                    "macro_f1": 0.85 - 0.005 * m_idx + 0.001 * ep,
                    "threshold": 0.55,
                    "score": 0.30 - 0.01 * ep,
                    "retention_drop": 0.02 + 0.005 * m_idx,
                    "passed_guard": True,
                    "agreement": 0.91,
                    "median_max_confidence_r": 0.94,
                }
                candidates.append(c)
                records[str(ep)] = {
                    "timing": {
                        "mask_seconds": mask_s,
                        "update_seconds": update_s,
                        "compute_seconds": mask_s + update_s,
                    },
                    "validation_seconds": 0.8,
                    "persistence_seconds": 0.2,
                }
            runs.append(
                {
                    "run_name": rname,
                    "attempt": 1,
                    "status": "complete",
                    "timing": {
                        "mask_seconds": mask_s,
                        "update_seconds": update_s,
                        "compute_seconds": mask_s + update_s,
                    },
                    "records": records,
                }
            )
            events.append(
                {"utc": "2026-12-26T18:01:00+00:00", "event": "trial_complete", "run": rname}
            )

    cand_bytes = b"".join(canonical_json_bytes(c) + b"\n" for c in candidates)
    cand_path = session_dir / "candidates.jsonl"
    cand_path.write_bytes(cand_bytes)

    manifest: dict = {
        "mode": mode,
        "status": status,
        "target_public_id": "P25",
        "seed": 0,
        "configs": configs,
        "runs": runs,
        "events": events,
        "candidate_count": len(candidates),
        "candidates_sha256": sha256_file(cand_path),
        "reference_sha256": sha256_file(ref_path),
    }

    if include_selection:
        sel = {
            "finetuning": candidates[0],
            "shared_rl_salun": {
                "pair": [0.001, epochs[-1]],
                "eligible": True,
                "failed_methods": [],
            },
        }
        sel_path = session_dir / "selection.json"
        sel_path.write_text(json.dumps(sel, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest["selection_sha256"] = sha256_file(sel_path)

    manifest_digest = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
    manifest_text = (
        json.dumps({**manifest, "manifest_sha256": manifest_digest}, indent=2, sort_keys=True)
        + "\n"
    )
    (session_dir / "run_manifest.json").write_text(manifest_text, encoding="utf-8")
    return session_dir


def test_tuning_notebook_cells_parse_and_enforce_safety_contract() -> None:
    cells = _nb_code_cells()
    assert len(cells) >= 7
    for idx, src in cells:
        ast.parse(src, filename=f"tuning_p25_colab.ipynb#cell-{idx}")

    all_text = _nb_all_text()
    all_code = "\n".join(src for _, src in cells)

    for forbidden in (
        "github.com",
        "GITHUB_TOKEN",
        "git clone https",
        "drive.google.com",
        "@gmail.com",
        "1cW_Oy0Vi2w",
        "1ubEDe1OrXEBg",
        "APPROVED_DEPENDENCY_OVERRIDES",
    ):
        assert forbidden not in all_text, f"Forbidden token in notebook: {forbidden}"

    first_cell = cells[0][1]
    assert 'os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"' in first_cell
    assert "import torch" not in first_cell
    assert 'EXECUTION_MODE = "prepare_only"' in first_cell
    assert "CONFIRM_SMOKE_EXECUTION = False" in first_cell
    assert "CONFIRM_OFFICIAL_EXECUTION = False" in first_cell
    assert "ALLOW_RESUME = False" in first_cell

    # Fresh-kernel src activation & module origin verification must be present.
    assert "sys.path.insert(0, str(src_dir))" in all_code
    assert "importlib.invalidate_caches()" in all_code
    assert "is_relative_to(src_dir)" in all_code

    # Dedicated Results & Logs section must be present.
    assert "## 7. Results & Logs" in all_text
    assert "generate_session_reports" in all_code

    for duplicated_algo in ("train_unlearned", "salun_mask", "CrossEntropyLoss", "optim.SGD"):
        assert duplicated_algo not in all_code
    assert '"cp", "-r"' not in all_code


def test_offline_bundle_roundtrip_and_fresh_kernel_import(tmp_path: Path) -> None:
    src_repo = tmp_path / "s"
    commit_sha = _init_clean_repo(
        src_repo,
        extra_files={
            "src/forget_me/__init__.py": 'MARKER = "fresh-checkout"\n',
            "src/forget_me/colab_tuning.py": 'ORIGIN = "cloned-src"\n',
        },
    )
    bundle_path = tmp_path / "b" / "r.bundle"

    meta = create_offline_git_bundle(src_repo, bundle_path, rev="HEAD")
    assert meta["commit_sha"] == commit_sha
    assert Path(meta["sidecar_path"]).is_file()

    (src_repo / "dirty.txt").write_text("untracked\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="dirty repository"):
        create_offline_git_bundle(src_repo, tmp_path / "b" / "dirty.bundle")

    dest_dir = tmp_path / "d"
    cloned = clone_from_offline_bundle(
        bundle_path=bundle_path,
        expected_bundle_sha256=meta["bundle_sha256"],
        dest_dir=dest_dir,
        expected_commit=commit_sha,
    )
    assert cloned["head"] == commit_sha
    assert cloned["git_clean"] is True

    # Simulate a clean kernel with NO preinstalled forget_me on PYTHONPATH.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    probe = (
        "import importlib, pathlib, sys; "
        f"src = pathlib.Path({str((dest_dir / 'src').resolve())!r}).resolve(); "
        "sys.path.insert(0, str(src)); "
        "importlib.invalidate_caches(); "
        "import forget_me, forget_me.colab_tuning as ct; "
        "assert pathlib.Path(forget_me.__file__).resolve().is_relative_to(src); "
        "assert pathlib.Path(ct.__file__).resolve().is_relative_to(src); "
        "assert forget_me.MARKER == 'fresh-checkout' and ct.ORIGIN == 'cloned-src'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        clone_from_offline_bundle(
            bundle_path=bundle_path,
            expected_bundle_sha256="0" * 64,
            dest_dir=tmp_path / "bad_sha",
            expected_commit=commit_sha,
        )


def test_shared_six_package_dependency_check_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import forget_me.runtime_dependencies as rt_deps

    req = tmp_path / "requirements.txt"
    req.write_text(
        "\n".join(
            [
                "torch==2.16.0",
                "torchvision==0.29.2",
                "numpy==2.5.5",
                "scikit-learn==1.9.1",
                "pillow==12.3.0",
                "pyyaml==6.0.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cu_ok = {
        "torch": "2.16.0+cu130",
        "torchvision": "0.29.2+cu130",
        "numpy": "2.5.5",
        "scikit-learn": "1.9.1",
        "pillow": "12.3.0",
        "pyyaml": "6.0.5",
    }

    # 1. Matching base versions with +cu130 build suffix pass via shared checker.
    monkeypatch.setattr(rt_deps.metadata, "version", lambda name: cu_ok[name])
    diag = collect_environment_diagnostics(requirements_path=req, strict_dependency_check=True)
    expected_checker = "forget_me.runtime_dependencies.verify_runtime_dependencies"
    assert diag["dependency_checker"] == expected_checker
    assert diag["dependency_check"]["mismatches"] == {}
    assert diag["dependency_check"]["versions"]["torch"] == "2.16.0+cu130"
    assert diag["dependency_check"]["base_versions"]["torch"] == "2.16.0"

    # 2. Different torch base version (2.14.1+cu130 vs 2.16.0) is rejected.
    bad_torch = {**cu_ok, "torch": "2.14.1+cu130"}
    monkeypatch.setattr(rt_deps.metadata, "version", lambda name: bad_torch[name])
    with pytest.raises(RuntimeError, match="Unapproved runtime dependency mismatch"):
        collect_environment_diagnostics(requirements_path=req, strict_dependency_check=True)

    # 3. NumPy mismatch (2.4.6 vs 2.5.5) is rejected.
    bad_numpy = {**cu_ok, "numpy": "2.4.6"}
    monkeypatch.setattr(rt_deps.metadata, "version", lambda name: bad_numpy[name])
    with pytest.raises(RuntimeError, match="numpy"):
        collect_environment_diagnostics(requirements_path=req, strict_dependency_check=True)


def test_dataset_archive_safety_and_trusted_metadata_preservation(tmp_path: Path) -> None:
    bad_tar = tmp_path / "unsafe.tar.gz"
    bad_sha = _make_tar_gz(bad_tar, {"../escape.txt": b"boom"})
    with pytest.raises(ValueError, match="Unsafe tar member path"):
        inspect_and_extract_tar_gz(bad_tar, bad_sha, tmp_path / "out_bad_path")

    code_tar = tmp_path / "code.tar.gz"
    code_sha = _make_tar_gz(code_tar, {"data/evil.py": b"print('hi')\n"})
    with pytest.raises(ValueError, match="Executable or script member"):
        inspect_and_extract_tar_gz(code_tar, code_sha, tmp_path / "out_bad_code")

    repo = tmp_path / "repo"
    (repo / "data/manifests").mkdir(parents=True)
    (repo / "data/splits").mkdir(parents=True)
    (repo / "data/duplicates").mkdir(parents=True)

    manifest_bytes = b"relative_path,identity,sha256\nlfw_home/lfw_funneled/A/1.jpg,A,abc\n"
    splits_doc = {
        "classes": [{"public_id": "P25", "class_index": 25, "identity": "X"}],
        "samples": [{"path": "lfw_home/lfw_funneled/A/1.jpg", "partition": "train"}],
    }
    splits_bytes = (json.dumps(splits_doc, indent=2) + "\n").encode("utf-8")
    name_map_bytes = (
        json.dumps({"P25": {"class_index": 25, "identity": "X"}}, indent=2) + "\n"
    ).encode("utf-8")
    repo_targets_bytes = (
        json.dumps({"target_public_ids": ["P25", "P21", "P24", "P05", "P58"]}, indent=2) + "\r\n"
    ).encode("utf-8")
    arch_targets_bytes = (
        json.dumps({"target_public_ids": ["P25", "P21", "P24", "P05", "P58"]}) + "\n"
    ).encode("utf-8")

    (repo / "data/manifests/images.csv.sha256").write_text(
        f"{_sha256_bytes(manifest_bytes)}  data/manifests/images.csv\n", encoding="utf-8"
    )
    (repo / "data/splits/splits.json.sha256").write_text(
        f"{_sha256_bytes(splits_bytes)}  data/splits/splits.json\n", encoding="utf-8"
    )
    (repo / "data/splits/targets.json").write_bytes(repo_targets_bytes)
    (repo / "data/duplicates/near_pairs_sha256.csv").write_text(
        "sha256_a,sha256_b\n", encoding="utf-8"
    )

    bundle = tmp_path / "dataset.tar.gz"
    bundle_sha = _make_tar_gz(
        bundle,
        {
            "data/manifests/images.csv": manifest_bytes,
            "data/splits/splits.json": splits_bytes,
            "data/splits/name_map.json": name_map_bytes,
            "data/splits/targets.json": arch_targets_bytes,
            "data/raw/lfw_home/lfw_funneled/A/1.jpg": b"fakejpg",
        },
    )

    staged = stage_verified_dataset(
        repo_dir=repo,
        archive_path=bundle,
        scratch_extract_dir=tmp_path / "scratch_ext",
        expected_archive_sha256=bundle_sha,
        expected_name_map_sha256=_sha256_bytes(name_map_bytes),
        check_full_counts=False,
    )
    assert staged["trusted_metadata_preserved"] is True
    assert staged["duplicate_source"] == "near_pairs_sha256.csv"
    assert (repo / "data/splits/targets.json").read_bytes() == repo_targets_bytes


def test_loose_baseline_checkpoint_and_writable_preflight(tmp_path: Path) -> None:
    src_dir = tmp_path / "drive_ro" / "original_P25_s0_rep_a_ea2e4948"
    src_dir.mkdir(parents=True)
    pt_bytes = b"synthetic-checkpoint-bytes"
    pt_sha = _sha256_bytes(pt_bytes)
    (src_dir / "model.pt").write_bytes(pt_bytes)
    (src_dir / "config.yaml").write_text("method: original\n", encoding="utf-8")
    (src_dir / "val_metrics.json").write_text('{"val_macro_f1": 0.87}\n', encoding="utf-8")
    meta = {
        "commit_sha": "d9d5cd6f939eacec045f65c4749ea3457ffdfb76",
        "git_clean": True,
        "git_dirty": False,
        "status": "complete",
        "seed": 0,
        "target_public_id": "P25",
        "num_classes": 62,
        "split_sha256": "2659185d412d8868c239ea98246c35c8ecdcd72d9158b220ceac44d7becd3955",
        "output_checkpoint": pt_sha,
    }
    (src_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    info = verify_and_stage_baseline_checkpoint(
        source_run_dir=src_dir,
        dest_run_dir=tmp_path / "staged" / "rep_a",
        expectation=BaselineExpectation("original_rep_a", pt_sha, len(pt_bytes), 62),
    )
    assert info["model_sha256"] == pt_sha

    persist_dir = tmp_path / "private_drive" / "smoke_s1"
    with pytest.raises(ValueError, match="cannot overlap"):
        preflight_writable_session(
            persist_root=src_dir / "nested",
            readonly_input_roots=(src_dir,),
            min_free_gib=0.01,
        )
    res = preflight_writable_session(
        persist_root=persist_dir, readonly_input_roots=(src_dir,), min_free_gib=0.01
    )
    assert res["readback_verified"] is True and res["probe_cleaned"] is True


def test_shared_cli_gates(tmp_path: Path) -> None:
    orig_pt = tmp_path / "orig.pt"
    ret_pt = tmp_path / "ret.pt"
    orig_pt.write_bytes(b"o")
    ret_pt.write_bytes(b"r")
    commit = "54fa0a762070e70af813dc2ca64750d6720ab548"

    with pytest.raises(RuntimeError, match="confirm_smoke"):
        build_runner_command(
            python_executable=sys.executable,
            script_path=tmp_path / "tune_p25_s0.py",
            original_checkpoint=orig_pt,
            retrain_checkpoint=ret_pt,
            out_dir=tmp_path / "out1",
            persist_root=tmp_path / "p1",
            expected_commit=commit,
            mode="smoke",
            confirm_smoke=False,
        )
    cmd = build_runner_command(
        python_executable=sys.executable,
        script_path=tmp_path / "tune_p25_s0.py",
        original_checkpoint=orig_pt,
        retrain_checkpoint=ret_pt,
        out_dir=tmp_path / "out1",
        persist_root=tmp_path / "p1",
        expected_commit=commit,
        mode="smoke",
        confirm_smoke=True,
    )
    assert "--mode" in cmd and "smoke" in cmd and "--persist-root" in cmd


def test_results_and_logs_complete_smoke_and_official_sessions(tmp_path: Path) -> None:
    # 1. Complete 3-candidate smoke session -> grouped bars + 7 PNGs + redacted events.
    smoke_dir = _build_synthetic_session(
        tmp_path / "smoke_complete",
        mode="smoke",
        status="complete",
        completed_methods=("fine_tuning", "rl", "salun"),
        lrs=(0.001,),
        epochs=(1,),
        include_selection=False,
    )
    manifest_before = sha256_file(smoke_dir / "run_manifest.json")
    smoke_rep = generate_session_reports(session_dir=smoke_dir)
    assert sha256_file(smoke_dir / "run_manifest.json") == manifest_before
    assert smoke_rep["summary"]["is_smoke"] is True
    assert smoke_rep["summary"]["is_complete"] is True
    assert "SMOKE DATA" in smoke_rep["summary"]["label"]
    assert "NO METHOD RANKING" in smoke_rep["summary"]["label"]
    assert Path(smoke_rep["screenshots_dir"]).is_dir()

    with Path(smoke_rep["validation_summary_csv"]).open(encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 3

    events_text = Path(smoke_rep["events_jsonl"]).read_text(encoding="utf-8")
    assert "/content/drive/MyDrive/secret" not in events_text
    assert "<redacted>" in events_text

    graph_names = {Path(p).name for p in smoke_rep["generated_graphs"]}
    expected_graphs = {
        "target_recognition_rate.png",
        "retention_macro_f1.png",
        "rejection_rate.png",
        "other_identity_share.png",
        "lr_comparison.png",
        "runtime_comparison.png",
        "salun_mask_time.png",
    }
    assert graph_names == expected_graphs
    for g in smoke_rep["generated_graphs"]:
        assert Path(g).stat().st_size > 1000

    # 2. Complete 36-candidate official session -> learning curves + selection summary.
    off_dir = _build_synthetic_session(
        tmp_path / "official_complete",
        mode="official",
        status="complete",
        completed_methods=("fine_tuning", "rl", "salun"),
        lrs=(0.001, 0.003, 0.01),
        epochs=(1, 3, 5, 10),
        include_selection=True,
    )
    off_rep = generate_session_reports(session_dir=off_dir)
    assert off_rep["summary"]["is_smoke"] is False
    assert off_rep["summary"]["is_complete"] is True
    assert off_rep["summary"]["candidate_count"] == 36
    rendered = format_validation_summary(off_rep["summary"])
    assert "OFFICIAL VALIDATION ONLY" in rendered
    assert "Selected FT:" in rendered
    assert {Path(p).name for p in off_rep["generated_graphs"]} == expected_graphs


def test_results_and_logs_incomplete_and_corrupted_sessions(tmp_path: Path) -> None:
    # 1. Incomplete / interrupted session -> clearly labelled, never fabricates missing trials.
    inc_dir = _build_synthetic_session(
        tmp_path / "smoke_interrupted",
        mode="smoke",
        status="interrupted",
        completed_methods=("fine_tuning",),
        lrs=(0.001,),
        epochs=(1,),
    )
    inc_rep = generate_session_reports(session_dir=inc_dir)
    assert inc_rep["summary"]["is_complete"] is False
    assert "INCOMPLETE / INTERRUPTED (1/3 trials)" in inc_rep["summary"]["label"]
    with Path(inc_rep["validation_summary_csv"]).open(encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 1

    # 2. Corrupted candidates.jsonl -> rejected before rendering.
    bad_cand = _build_synthetic_session(tmp_path / "corrupt_cand", mode="smoke", status="complete")
    (bad_cand / "candidates.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt candidates.jsonl"):
        generate_session_reports(session_dir=bad_cand)

    # 3. Corrupted run_manifest.json (manifest_sha256 mismatch) -> rejected before rendering.
    bad_man = _build_synthetic_session(tmp_path / "corrupt_man", mode="smoke", status="complete")
    m = json.loads((bad_man / "run_manifest.json").read_text(encoding="utf-8"))
    m["candidate_count"] = 99
    (bad_man / "run_manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        load_validation_summary(bad_man)

    # 4. Unexpected selection.json in smoke mode -> rejected.
    bad_sel = _build_synthetic_session(tmp_path / "bad_smoke_sel", mode="smoke", status="complete")
    (bad_sel / "selection.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must not emit selection.json"):
        load_validation_summary(bad_sel)
