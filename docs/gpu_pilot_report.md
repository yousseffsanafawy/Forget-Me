# GPU Pilot Report — Sprint 2 (Original ×2, Retrain ×1)

Date: 2026-12-25
Pilot commit: `8d2ed9856cda5cec82f1e828f698abeb41209a5f` (`sprint-2`)
Runtime: CUDA, PyTorch 2.14.1+cu130, numpy 2.5.5, seed 0, 15 epochs, target P25
Split: repaired split SHA-256 `2659185d412d8868c239ea98246c35c8ecdcd72d9158b220ceac44d7becd3955`

> **Historical vs new:** sections "Results" through "Retrain validation samples"
> document the historical GPU pilot (commit `8d2ed98`, code before provenance and
> reproducibility hardening). The "Sprint 2 finalization" and "Final reproducibility
> audit" sections describe the new strict/warn-only configuration for future runs.
> Historical metadata and checkpoints were not altered.

## Results (validation only — not test)

| Run | Validation Accuracy | Validation Macro-F1 | Best Epoch |
|---|---:|---:|---:|
| Original rep_a | 0.909699 | 0.868791 | 8 |
| Original rep_b | 0.909699 | 0.867205 | 7 |
| Retrain | 0.931741 | 0.904459 | 14 |

- All runs completed 15 epochs.
- Original uses 62 classes; Retrain uses 61.
- Reproducibility (Original rep_a vs rep_b): macro-F1 delta **0.0015859**
  (0.8687908815 vs 0.8672049824); accuracy identical (0.909699).
- These are validation metrics, not test metrics.

## Artifact preservation

All three run folders are present under `artifacts/runs/` and were not modified:

| Folder | Files | model.pt SHA256 |
|---|---|---|
| `original_P25_s0_rep_a_9d42ad0d` | config.yaml, meta.json, model.pt, val_metrics.json | `ceebd858bda7e3714617845823e8f4c8e78f3a9ac138e66fe75b9dbdb93db506` |
| `original_P25_s0_rep_b_9d42ad0d` | config.yaml, meta.json, model.pt, val_metrics.json | `4fc53d6e5fdb3d1d85a331841e4e8d0ff5fa4634715e9a37e6c688af370f77f5` |
| `retrain_P25_s0_retrain_7f6fd11b` | config.yaml, meta.json, model.pt, val_metrics.json | `010144e1ac1a07c97e99205ee07f31dad2123e3b8046774ec6437d04791f3fa7` |

Each checkpoint SHA256 matches the corresponding `meta.json` → `output_checkpoint`.
`artifacts/` is gitignored (`.gitignore` line 26 at `8d2ed98`); no checkpoints, raw LFW
images, face crops, or identity-bearing data are tracked. The worktree was clean
when the pilot artifacts were collected; the Sprint 2 finalization changes in this
working tree are uncommitted.

Both Original repetitions are kept for reproducibility. The Original checkpoint is the
unlearning starting point; the Retrain checkpoint is the reference baseline.

## `git_dirty: true` — investigation

- All three `meta.json` report `git_dirty: true` and `commit_sha` `8d2ed98...`.
- The metadata records only the boolean, not the modified/untracked file list; the exact
  files at training time are **not recoverable** from the artifacts.
- Committed `.gitignore` at `8d2ed98` ignores `artifacts/`, `*.egg-info/`, `__pycache__/`,
  `.pytest_cache/`/`.ruff_cache/`/`.mypy_cache/`, `*.log`, `data/raw/`,
  `data/splits/splits.json`, `data/manifests/*`, `data/duplicates/*`. The run's own
  outputs (run folders, editable-install egg-info, caches, logs) are covered, so they are
  not the cause under the committed rules.
- Most likely: pre-existing uncommitted changes or untracked non-ignored files in the
  clone (e.g., an edited notebook/script or a stray file), or a clone using a non-committed
  `.gitignore`. This cannot be proven from the artifacts.
- `commit_sha` is the HEAD commit, so it is trustworthy as the commit; however, because
  the tree was dirty, the exact code could include uncommitted edits not present in that
  commit. The SHA alone does not prove the tree matched the commit.
- For future runs: use a fresh clone; record `git status --porcelain` (or a diff/stat and
  the dirty list) in `meta.json` before/after; derive `git_dirty` from that snapshot; and
  fail or warn when dirty. The current meta has no such field.

## Original checkpoint differences

- All 102 floating-point tensors differ; 20 non-float buffers (`num_batches_tracked`)
  also differ.
- Max absolute difference: **0.3718**; mean absolute difference: **0.00423** (over
  differing float tensors).
- Predictions differ on **12 of 299** validation samples; accuracy is identical
  (0.909699); macro-F1 is 0.8687908815 vs 0.8672049824 (delta 0.0015859, matching the
  stored metrics).
- Data order is not the cause: the shuffled batch order is identical across two seeded
  runs (verified), and repeated CPU runs produced identical checkpoints (smoke: same
  SHA, delta 0.0).
- Historical code: `deterministic_flags()` was called but its return value was discarded, and
  `torch.use_deterministic_algorithms` / `cudnn.deterministic` /
  `cudnn.benchmark=False` were set nowhere (grep). The intended determinism flags were not
  applied (fixed in the finalization section below).
- Conclusion: consistent with **nondeterministic CUDA kernels** (cuDNN algorithms/atomics)
  compounding over 15 epochs, not RNG/shuffle. A direct GPU reproduction could not be run
  here (CPU-only PyTorch), so the mechanism is strongly supported but not directly
  reproduced. The discrepancy is explained, not fixed; determinism remains off.

## Retrain validation samples

- Original validation: 299 unique samples.
- P25 validation: 6 samples.
- 299 − 6 = **293** = Retrain validation; verified set equality from `splits.json`
  (Retrain val = Original val minus P25 val; no missing or extra samples; 293 unique paths).
- Retrain history `n` is 293; Retrain `num_classes` is 61 (62 − 1).

## Sprint 2 finalization — provenance and reproducibility (2026-12-25)

Historical limitation (unchanged): the three Colab run metadata files recorded only
`commit_sha` and `git_dirty`; they did not capture the modified/untracked file list, so
that list remains unrecoverable. Historical `meta.json` files were not modified, and the
three pilot run folders/checkpoints were re-hashed and are unchanged.

New provenance (future runs only): before training, `execute_run` captures HEAD, branch,
`git status --porcelain`, a tracked diff summary (`git diff --stat` +
`git diff --cached --stat`) and the clean flag, and stores them in `meta.json` as
`git_branch`, `git_status_porcelain`, `git_tracked_diff`, `git_clean`/`git_dirty`
(alongside `commit_sha`). `--require-clean` refuses to train before creating a run
folder when the tree is dirty (verified: exit 1, no run folder).

New reproducibility behavior (at that step): `deterministic_flags()` now applies its
settings instead of discarding them — `cudnn.benchmark=False`,
`cudnn.deterministic=True`, and `torch.use_deterministic_algorithms(True, warn_only=True)`
— and stores them in `meta.json` → `deterministic`. `warn_only=True` means operations
without a deterministic implementation warn and may remain nondeterministic. Strict mode
(`warn_only=False`) and `off` were added in the final audit below. Bitwise
reproducibility is not claimed or verified on the target GPU. The historical GPU runs
used the previous code (flags not applied), so their observed checkpoint divergence is
unchanged.

Verification: `pytest` 33 passed (28 before the final audit; see below); `ruff check .` clean; new `tests/test_provenance.py`
(6 tests) covers clean/dirty provenance, refusal before training, applied flags and the
CLI flag. Changed files: `src/forget_me/utils/provenance.py` (new),
`src/forget_me/utils/reproducibility.py`, `src/forget_me/training/train.py`,
`scripts/train_original.py`, `scripts/train_retrained.py`,
`tests/test_provenance.py` (new), `notebooks/pilot_colab.ipynb`,
`docs/gpu_pilot_report.md`. Committed on `sprint-2` by this commit; not pushed or merged.

## Final reproducibility audit (2026-12-25)

- `CUBLAS_WORKSPACE_CONFIG`: `configure_determinism` sets `:4096:8` before any CUDA call
  and records it; the notebook sets it in its setup cell before the CUDA check. A
  fresh-process test confirms the value and `cuda_initialized_at_configure: false`. If
  CUDA was already initialized, the flag is reported as True (cuBLAS determinism may
  not take effect).
- RNG seeding: `set_seed` seeds Python, NumPy, PyTorch CPU and (when available) PyTorch
  CUDA via `manual_seed_all`. A mocked test asserts all four receive the same seed; a
  CPU test asserts reproducible sequences.
- Strict mode: `--deterministic-mode {warn_only,strict,off}` (default warn_only). Strict
  calls `use_deterministic_algorithms(True, warn_only=False)`, so unsupported
  nondeterministic ops fail clearly; warn-only remains available and documented. The
  notebook uses strict for all three runs and asserts
  `meta["deterministic"]["mode"] == "strict"` and the cuBLAS value.
- Tests: 33 passed; ruff clean; new `tests/test_determinism.py` (5 tests) covers
  CUBLAS-before-CUDA in a fresh subprocess, all-four RNG seeding, reproducible CPU
  sequences, strict/warn_only/off behavior, and notebook wiring.
- Changed files: `src/forget_me/utils/reproducibility.py`,
  `src/forget_me/training/train.py`, `scripts/train_original.py`,
  `scripts/train_retrained.py`, `notebooks/pilot_colab.ipynb`,
  `tests/test_determinism.py` (new), `docs/gpu_pilot_report.md`. Committed on
  `sprint-2` by this commit; not pushed or merged.
- Historical pilot artifacts/metadata were not altered (re-verified: model hashes match,
  historical `meta.json` files still lack the new mode field).

## Status / unresolved

- Checkpoint hash difference: root cause identified (CUDA nondeterminism; determinism
  flags not applied) but not fixed; direct GPU reproduction outstanding.
- Historical `git_dirty: true`: file list not recoverable; cause inferred, not proven.
- Provenance/reproducibility hardening and the strict mode/notebook wiring are
  implemented and tested; committed on `sprint-2` but not pushed.
- No Sprint 3, no merge to `main`, no push, no test-set evaluation, no deletion or
  replacement of pilot artifacts.