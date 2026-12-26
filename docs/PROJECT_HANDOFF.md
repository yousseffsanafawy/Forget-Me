# Project Handoff — Forget Me / Sprint 3

**Status:** documentation-only handoff
**Date:** 2026-12-26 (UTC)
**Scope:** record completed work, the approved P25/seed-0 tuning protocol, current Git state, smoke evidence, Colab deployment blockers, and the required next steps.
**This document does not claim that Colab is ready, that the approved tuning has started, or that final test evaluation has happened.**

## Status summary

| Workstream | Status |
|---|---|
| Sprint 0 scaffold | Completed |
| Sprint 1 data audit, duplicates, targets, splits | Completed |
| Sprint 2 Original/Retrain training, validation metrics, provenance/reproducibility hardening | Completed; baseline validation runs exist |
| Sprint 3 baseline artifacts | Present; validation-only; provenance audited |
| Unlearning/tuning implementation | Implemented and unit-tested; smoke-tested; not experimentally validated |
| Approved 10-epoch P25/seed-0 tuning | Not started |
| GPU strict-determinism verification | Blocked / not verified |
| Colab deployment readiness | Blocked / not ready |
| Full 63-run matrix / Sprint 4 | Not started |
| Final test evaluation | Not started; prohibited until all tuning/model-selection decisions are frozen |

Status terms used below: **completed**, **implemented**, **tested**, **smoke-tested**, **experimentally validated**, **blocked**, and **not started**.

---

## 1. Completed Sprints 0, 1, and 2

### Sprint 0 — Scaffold (completed)

Repository scaffold, requirements, ignore rules, configuration/seed/hashing utilities, and project structure were established. Sprint 0 involved no data access and no training. Its acceptance was environment/setup and test/tooling checks; those checks are covered by the repository test suite and Ruff configuration.

### Sprint 1 — Data audit, duplicates, targets, and splits (completed)

`scripts/audit_lfw.py`, `scripts/audit_duplicates.py`, and `scripts/build_splits.py` were implemented and used to establish the LFW funneled audit, duplicate reports, target selection, and frozen splits. `docs/DATA_AUDIT.md` and `docs/DATA_PROTOCOL.md` record the source, hashes, counts, split rule, and limitations.

Key recorded facts:

- LFW funneled source: 13,233 images, 5,749 identities; archive size 243,346,528 bytes; extracted size 250,937,116 bytes; archive SHA-256 `b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a`.
- Manifest SHA-256: `8637e21f082fe283218899ccbd9358340939dec8c8a3055a87b49bea6f4ae78a`.
- Frozen split SHA-256: `2659185d412d8868c239ea98246c35c8ecdcd72d9158b220ceac44d7becd3955`.
- Split totals: train 1,823 / validation 299 / probe 299 / test 602.
- Five selected targets: P25, P21, P24, P05, P58; pilot target P25.
- Cross-partition duplicate repair was applied per the approved Gate 1 decision; the split SHA reflects the repaired split.
- `data/splits/splits.json`, `data/manifests/images.csv`, `data/duplicates/near.csv`, and `data/splits/name_map.json` are local/git-ignored because they contain person names or path names. Only name-free hashes/sidecars and public-ID targets are tracked.

Sprint 1 completed without training and without final test evaluation.

### Sprint 2 — Original, Retrain, validation metrics, and provenance (completed)

Sprint 2 implemented the dataset class/transforms, ResNet-18 model/head mapping, Original and Retrain trainers, validation metrics/threshold logic, and provenance/reproducibility hardening. The historical GPU pilot report is `docs/gpu_pilot_report.md`; it documents an earlier pilot at commit `8d2ed9856cda5cec82f1e828f698abeb41209a5f` and later finalization work.

Sprint 2 established:

- Original uses 62 outputs; Retrain uses 61.
- Retrain class mapping: `new = old if old < target else old - 1`.
- Validation threshold and outcome logic, including the fixed 61-label retention macro-F1 used by the tuning protocol.
- Provenance capture and determinism flags; strict/warn-only/off modes.
- The historical pilot showed Original replication differences consistent with nondeterministic CUDA kernels when determinism flags were not applied; later hardening addressed the flags. Bitwise GPU reproducibility is not claimed unless verified on the target GPU.

The current Sprint 3 baseline is a separate, later artifact set described in section 2. Sprint 2 completion is not a claim that final test evaluation has occurred.

---

## 2. Sprint 3 baseline results and provenance

The baseline is validation-only. No final test evaluation was run.

- Baseline commit recorded by the audit: `d9d5cd6f939eacec045f65c4749ea3457ffdfb76`.
- Current HEAD is `638f98fad47072978c95ea8873ddd62dfd03da8b` (`fix: verify regenerated LFW manifest by path`); the baseline commit is not the current working-tree HEAD.
- Baseline archive: `artifacts/runs/sprint-3-baseline/forget-me-runs.zip`.
- Archive size: 125,897,081 bytes.
- Archive SHA-256: `17c25f6299feba876cf6cb54c12a31985b6d03fa47cb708e2fe1005754f85f7d`.

Baseline validation results:

| Run | Validation accuracy | Validation macro-F1 |
|---|---:|---:|
| Original P25 seed 0 rep_a | 0.916388 | 0.873851 |
| Original P25 seed 0 rep_b | 0.916388 | 0.873851 |
| Retrain P25 seed 0 | 0.928328 | 0.893830 |

Provenance and integrity notes:

- Original uses 62 classes; Retrain uses 61.
- Training seed 0; strict deterministic settings; clean provenance were reported by the baseline audit.
- Original rep_a and rep_b produced identical checkpoints and identical validation metrics. The metadata differs only in run ID and elapsed seconds; the runs used separate commands and separate output directories. This is consistent with strict deterministic execution, not a duplicated/reused run.
- All three runs passed provenance and artifact-integrity checks in the baseline audit, including the generated-report backup and checksums.
- The three checkpoint entries in the archive are:
  - `.../original_P25_s0_rep_a_ea2e4948/model.pt`, SHA-256 `a5a542a0d71c063cca8c72c0bced30c75f21ced479c057bf9c4c45ea5dadce23`, size 44,905,739 bytes.
  - `.../original_P25_s0_rep_b_ea2e4948/model.pt`, same SHA-256/size as rep_a.
  - `.../retrain_P25_s0_retrain_bc17f8e3/model.pt`, SHA-256 `62dcfffa7c1d832a99d4fa249bf1a535b478a792961b881983934287ea322473`, size 44,903,691 bytes.
- `artifacts/` is gitignored. The baseline archive and checkpoints are local/ignored artifacts; they were not overwritten or committed.
- The baseline results are not final test results and are not a method ranking.

---

## 3. Implemented but not experimentally validated unlearning/tuning code

The following implementation exists on branch `sprint-3` as uncommitted working-tree files:

- `src/forget_me/unlearning/__init__.py` — exports protocol helpers.
- `src/forget_me/unlearning/metrics.py` — retained class IDs, Retrain-to-original mapping, R-only threshold calibration, fixed 61-label macro-F1, outcome shares, agreement, retention drop, and the combined selection score.
- `src/forget_me/unlearning/selection.py` — `Candidate`, Fine-tuning selection/fallback, and shared RL/SalUn eligibility/fallback/tie logic.
- `src/forget_me/unlearning/data.py` — train/validation-only loaders, test-partition guard, and shared random-label generation.
- `src/forget_me/unlearning/methods.py` — Fine-tuning, RL, and SalUn training from the Original checkpoint; SalUn mask/masked updates; checkpoint saving.
- `src/forget_me/unlearning/tuning.py` — checkpoint evaluation on F/R, independent thresholds, Retrain reference predictions, and candidate construction.
- `scripts/tune_p25_s0.py` — P25/seed-0 9-run driver; writes configs, candidate records, reference/selection/manifests.
- `tests/test_tuning_protocol.py` — 11 protocol tests covering the requested cases.

Status: **implemented and unit-tested**; **smoke-tested**; **not experimentally validated** for the approved 10-epoch tuning. No approved 9-run tuning has been executed. The code has known deployment/provenance gaps listed in section 8; these are not fixed in this documentation-only task.

The runner’s intended matrix is 3 methods × 3 LRs = 9 runs, 10 epochs each, checkpoints at `{1,3,5,10}` (36 checkpoints). The implementation is P25-specific: `run_method` hardcodes `target_public_id: "P25"` in its run config. It is not a general multi-target runner without a protocol/config change.

---

## 4. Latest verification status (actual)

Verified at 2026-12-26T06:43:19Z on branch `sprint-3` before this handoff file was created, and rechecked after creating this file:

| Check | Command | Result |
|---|---|---|
| Full test suite | `.venv/Scripts/python.exe -m pytest -o addopts='' -q` | **64 passed** (recheck after handoff; earlier run: 64 passed in 83.26s) |
| Ruff | `.venv/Scripts/ruff.exe check .` | **All checks passed** |
| Whitespace/diff check | `git diff --check` | **passed** (tracked changes) |
| New Markdown whitespace check | `git diff --no-index --check /dev/null docs/PROJECT_HANDOFF.md` | **no trailing-whitespace warnings**; exit 1 is expected because the new file differs from `/dev/null` |

The 64 tests include the 11 new protocol tests in `tests/test_tuning_protocol.py`. These are unit/smoke tests, not evidence of the approved 10-epoch tuning or final test performance.

---

## 5. Approved P25/seed-0 tuning protocol

This protocol is recorded in `docs/DEVIATIONS.md` as D-004. It is approved and must not be modified, including reducing epochs or changing the LR grid.

### Preserved protocol

- **Selection score (lower is better):**
  `target_rate + |reject_u − reject_r| + |retainF1_u − retainF1_r|`
  where `u` is the unlearned candidate and `r` is the Retrain reference.
- **Retention guard:** `retention_drop = retainF1_Original − retainF1_unlearned`; a candidate passes when `drop <= 0.05`.
- **LR grid:** `{1e-3, 3e-3, 1e-2}`.
- **Run epochs:** 10; validation checkpoints at `{1, 3, 5, 10}`.
- **Methods:** Fine-tuning, Random Labeling (RL), and SalUn.
- **Nine-run matrix:** 3 methods × 3 LRs = 9 runs, each 10 epochs, with 4 checkpoints per run (36 candidate checkpoints).
- Fine-tuning selects its own LR/epoch setting.
- RL and SalUn share one LR/epoch pair selected by their mean score and the approved joint guard.

### Clarifications

- Selection uses validation data only.
- `F` = the target identity’s validation images; `R` = all other selected identities’ validation images.
- Macro-F1 uses an explicit fixed list of 61 retained class IDs. The forgotten target is excluded from the label list, but all model outputs are retained, so predicting the target on a retained image counts as an error.
- Every candidate checkpoint gets its own threshold, calibrated on `R` only.
- Original and Retrain are calibrated independently.
- Threshold calibration uses the 5th percentile with explicit linear interpolation (`numpy.percentile(..., method="linear")`).
- Retrain rejection uses its own 61-way output and its own threshold.
- Retention drop uses the same `R` and seed; a candidate passes when `drop <= 0.05`.

### Shared RL/SalUn rules

- A shared pair is eligible only if both methods pass the guard.
- If no pair passes, choose the pair minimizing the worse of the two retention drops (`max(drop_RL, drop_SalUn)`).
- Mark each method that exceeds the guard as failed.
- Ties within `1e-12`: fewer epochs, then lower LR.

### Disclosed deviation and diagnostics

- The combined score is a disclosed deviation from `PLAN.md` §6.1. It is used **only for hyperparameter selection**; it is never a reported result and never a method-ranking score. Final reporting uses the separate project metrics.
- Diagnostics, which do not affect selection: each model’s threshold `tau`; median maximum confidence on `R`; other-outcome share on `F`; per-image prediction agreement with Retrain on `F` after mapping Retrain predictions to the common original class-ID space, keeping the forgotten target distinct.
- The protocol was finalized after baseline validation results were observed but before any unlearning results were produced.
- Selection uses validation data only. Test-set access remains prohibited until all tuning and model-selection decisions are frozen.

---

## 6. Exact current Git state and uncommitted implementation files

Current status after creating this handoff:

- Branch: `sprint-3` tracking `origin/sprint-3`.
- HEAD: `638f98fad47072978c95ea8873ddd62dfd03da8b`
- HEAD subject: `fix: verify regenerated LFW manifest by path`
- Status:
  - `M docs/DEVIATIONS.md` — contains D-004 and prior corrections; tracked modification.
  - `?? scripts/tune_p25_s0.py`
  - `?? src/forget_me/unlearning/`
  - `?? tests/test_tuning_protocol.py`
  - `?? docs/PROJECT_HANDOFF.md` — this new handoff file, created by this documentation-only task.

Untracked implementation files:

- `scripts/tune_p25_s0.py`
- `src/forget_me/unlearning/__init__.py`
- `src/forget_me/unlearning/data.py`
- `src/forget_me/unlearning/methods.py`
- `src/forget_me/unlearning/metrics.py`
- `src/forget_me/unlearning/selection.py`
- `src/forget_me/unlearning/tuning.py`
- `tests/test_tuning_protocol.py`

`git diff --stat` for tracked changes showed only `docs/DEVIATIONS.md` (82 insertions, 1 deletion); the new implementation files are untracked and therefore not in `git diff`. No commit or push was made. `artifacts/` is ignored; baseline artifacts were not overwritten.

The implementation is not in any commit. A fresh clone at `638f98f` will not contain the runner or unlearning package. Clean Git provenance therefore requires a user-approved commit/push or a versioned patch/archive of the exact working tree, followed by a clean tree at a known commit.

---

## 7. CPU smoke test results — smoke-test evidence only

A CPU smoke test was run to exercise the runner’s orchestration. It is **not** the approved tuning and is **not** experimental validation.

Smoke configuration:

- CPU-only PyTorch environment; no GPU.
- Small train/validation subsets: 16 target-class train images, 64 retained-class train images, 4 target validation images, and 16 retained-class validation images.
- `EPOCHS` and checkpoint epochs were temporarily reduced to 1 for the smoke; this is not the approved 10-epoch protocol.
- All 9 method/LR combinations were exercised.
- Result: 9/9 runs, 9 candidate records (one checkpoint per run), and a `selection.json` were produced.
- Smoke selection: Fine-tuning `3e-3` at epoch 1; RL/SalUn shared pair `1e-2` at epoch 1; both methods were guard-passing in the smoke; `candidate_count` was 9.
- The smoke did not use test images and did not run final test evaluation.

These smoke settings and metrics are not valid tuning results. Do not quote the smoke-selected LR/epoch pair or its scores as approved tuning outcomes. The smoke was evidence only that the runner’s data path, training path, evaluation path, and selection logic can execute on CPU.

---

## 8. Nine Colab deployment blockers from the readiness review

These blockers must be resolved or explicitly accepted before GPU execution. This handoff does not fix them.

1. **Uncommitted implementation and clean-provenance requirement.**
   The runner/unlearning code/tests are untracked; `docs/DEVIATIONS.md` is modified. A fresh Colab clone at `638f98f` lacks the implementation. Clean provenance requires a commit/push or versioned patch/archive and a clean tree at a known commit. Without this, `git status` will be dirty and provenance is not clean.

2. **PyTorch/CUDA version compatibility.**
   The project pins `torch==2.16.0` and `torchvision==0.29.2`. The checked CUDA indexes did not expose `2.16.0+cuda`; the only resolvable CUDA build was `2.11.0+cu128`. Do not silently substitute 2.11.0 for 2.16.0. Use a compatible preinstalled CUDA torch only if verified, or obtain/approve the correct CUDA build. If torch is CPU-only, stop; the runner would silently run CPU. The local `.venv` currently has `2.11.0+cu128`/`0.26.0+cu128` with CUDA available; that is an environment deviation from the pinned requirements and is not a committed/project-pinned state. It must be reverted or explicitly approved and does not make Colab ready.

3. **Missing checkpoint and environment provenance.**
   The runner saves configs, candidate records, selection, and a final `run_manifest.json`, but it does not save SHA-256 hashes of generated checkpoints, per-run environment/GPU/CUDA/determinism metadata, data hashes, or a manifest if the run is interrupted. `run_manifest.json` is written only after all 9 runs. These gaps must be fixed or post-processed before claiming clean provenance.

4. **Strict CUDA determinism not yet verified.**
   The runner uses strict deterministic algorithms (`torch.use_deterministic_algorithms(True, warn_only=False)`, deterministic cuDNN, `CUBLAS_WORKSPACE_CONFIG=:4096:8`). The CPU smoke does not prove CUDA behavior. A single GPU smoke is required; unsupported nondeterministic ops may fail. Bitwise GPU reproducibility is not claimed unless verified on the target GPU.

5. **Missing GPU enforcement.**
   The runner auto-selects CUDA if available, otherwise CPU. There is no hard assertion that a GPU is present. A CPU-only Colab runtime could silently start a multi-hour job. Add/use a preflight `assert torch.cuda.is_available()` and record the GPU/CUDA/cuDNN environment.

6. **Dataset bundle and metadata hash requirements.**
   The repository contains no raw images; `data/raw/`, `data/splits/splits.json`, `data/manifests/images.csv`, `data/duplicates/near.csv`, and `data/splits/name_map.json` are local/git-ignored. A prepared bundle is required. Verify the manifest SHA `8637e21f…`, split SHA `2659185d…`, and near-CSV SHA `b33b95ea…` (and record the restored `name_map.json` SHA). Do not run `scripts/audit_lfw.py`, `scripts/audit_duplicates.py`, or `scripts/build_splits.py` in the tuning environment: they scan/rewrite data and can touch the test partition. Image-level verification against the manifest reads every image, including test images; that must be done upstream or as an explicit approved data-preparation step, not in the tuning run.

7. **`name_map.json` hash and P25 index verification.**
   `name_map.json` has no committed hash. The current local SHA-256 is `c675cd938be32e19895e54c92b6d76105815b4ac9b951b2aad8044d6fd01be17`; record the Colab bundle hash and verify P25 maps to class index 25. A wrong name map invalidates target selection and must stop the run.

8. **No resume support and output-directory overwrite risk.**
   The runner has no resume/checkpoint-of-runs logic. Colab disconnects can lose the current run. It also does not refuse a non-empty `--out`; rerunning into the same directory can overwrite candidate/checkpoint files. Use a fresh output directory and a runtime that will not disconnect, or plan an explicit restart/recovery procedure. Do not reuse a partial output directory and assume resume.

9. **P25-specific runner limitation.**
   `run_method` hardcodes `target_public_id: "P25"` in the run config. This is acceptable for the P25/seed-0 pilot but not a general multi-target runner. Other targets require a protocol/config change and are out of scope for this handoff.

Additional operational constraints: no test-set access, no final test evaluation, and no retuning after results are observed. Colab disconnect/no-resume is also an operational risk under blocker 8.

---

## 9. Exact next steps, in dependency order

1. **Make the implementation deployable.**
   Obtain a user-approved commit/push or a versioned patch/archive of the exact working tree. Record the commit hash or patch/archive SHA-256. In Colab, clone/apply and verify `git status --porcelain` is empty. Do not call the tree clean while implementation files are untracked/modified.

2. **Restore and verify the dataset bundle.**
   Place the prebuilt raw LFW tree, manifest, splits, name map, and duplicate reports in the expected paths. Verify `data/splits/splits.json.sha256`, `data/manifests/images.csv.sha256`, and `data/duplicates/near.csv.sha256`; record the `name_map.json` SHA. Verify P25 class index 25. Do not run audit/build scripts in the tuning environment; do not access test images for regeneration.

3. **Transfer and verify the baseline checkpoints.**
   Upload/copy `artifacts/runs/sprint-3-baseline/forget-me-runs.zip`; verify ZIP SHA `17c25f62…`; extract only the Original rep_a and Retrain `model.pt` entries to new paths; verify their SHA-256 values (`a5a542a0…` and `62dcfffa…`). Do not overwrite the baseline archive or extract over `artifacts/runs/sprint-3-baseline`.

4. **Prepare the Colab runtime and dependencies.**
   Use a GPU runtime with Python `>=3.12`. Install/verify the project pins and CUDA PyTorch. Resolve the 2.16.0-vs-2.11.0 compatibility question explicitly. Run preflight asserts for CUDA, GPU name, CUDA/cuDNN versions, clean Git status, source checkpoint hashes, dataset metadata hashes, and name-map/P25 index. If any assert fails, stop.

5. **Fix or add runner provenance and guards before the full run.**
   Add generated checkpoint hashes; per-run and final environment/GPU/CUDA/determinism/data provenance; a final manifest that is written even on failure or a separate failure manifest; a non-empty-output guard; and a hard CUDA assertion. Decide explicitly whether resume is required; if not, document restart-from-fresh-output behavior. Do not change the approved protocol, epochs, or LR grid.

6. **Run a strict GPU smoke, then the approved 9-run tuning.**
   First run a single short GPU smoke with the exact strict runner to verify no unsupported-op failure and acceptable behavior. If it passes, run the approved 9-run matrix: 3 methods × 3 LRs, 10 epochs, checkpoints `{1,3,5,10}`. Save outputs to a fresh directory outside the repo, then archive/download all checkpoints, configs, candidate records, reference/selection/manifests, and a checkpoint-hash/provenance manifest. Verify 9 runs, 36 checkpoints, and the selection record. Do not access or evaluate the test split.

7. **Freeze decisions, then consider final test evaluation only as a separate gated step.**
   After the tuning run and human review of selection/guard outcomes, freeze all model/configuration decisions. Only then may the project’s designated final evaluation path run the test split once per checkpoint, with explicit approval. Do not retune, retry, or select on test results. This handoff does not perform or authorize that step.

---

## 10. Test-set access and freeze prohibition

Until all tuning and model-selection decisions are frozen and explicitly approved:

- Do not load, evaluate, tune on, retry on, or use the test split for model selection.
- Do not run final test evaluation.
- Do not claim final results, method rankings, or “Colab ready.”
- Do not substitute smoke metrics for approved tuning results.
- Do not modify the approved protocol, reduce epochs, or change the LR grid.

The only permitted final test evaluation is the project’s designated evaluation path, after tuning/model selection is frozen and a human gate is passed. This handoff performs no such evaluation.

---

## Unverified facts and limitations

- Colab itself was not accessed; the runtime, installed packages, GPU model, and CUDA/cuDNN behavior on Colab were not tested.
- Strict CUDA determinism was not verified on any GPU.
- The approved 10-epoch 9-run tuning was not executed.
- The full 63-run matrix / Sprint 4 was not started.
- Final test evaluation was not run and is prohibited in this handoff.
- Baseline metrics/provenance come from the prior baseline audit and the current local archive; the baseline training was not rerun in this documentation task.
- The actual Colab dataset bundle location/contents were not inspected; hashes are from the local project/docs and must be rechecked against the restored bundle.
- `name_map.json`’s current local SHA is recorded; the Colab bundle’s hash may differ and must be verified.
- The CPU smoke used a tiny subset and 1 epoch; its selection/results are not valid tuning evidence.
- No claim is made that the implementation is clean-committed, Colab-ready, or experimentally validated for unlearning/tuning.
