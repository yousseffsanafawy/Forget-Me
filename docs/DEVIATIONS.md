# DEVIATIONS

Record of deliberate differences from `PLAN.md` v2.1 / `SPRINTS.md`. Changes to a
frozen decision (SPRINTS §2) must be logged here and affected runs repeated.

## D-001 — Name-bearing data files stay local; only hashes and public IDs are committed

- **Plan says:** PLAN §8 describes `data/manifests/` and `data/splits/` as permitted
  metadata to track; SPRINTS 1.3 lists `data/splits/splits.json` and `targets.json`
  as outputs.
- **Actual:** `data/splits/splits.json`, `data/manifests/*` and `data/duplicates/*` are
  git-ignored because their paths contain person names. Committed instead:
  - `data/manifests/images.csv.sha256`
  - `data/splits/splits.json.sha256`
  - `data/splits/targets.json` — public IDs (`P##`) only, no names or paths
  - `data/duplicates/*.sha256`
- **Reason:** user instruction at the Sprint 0 approval (2026-12-24); `splits.json`
  contains person names in its file paths.
- **Impact:** a fresh clone has the split hash and the target IDs but not the split
  itself; rebuilding requires the local, git-ignored data. No training runs are
  affected yet (none exist).
- **Verified:** `git check-ignore` marks `splits.json` / `name_map.json` / the manifest
  and duplicate CSVs as ignored, while the `.sha256` sidecars and `targets.json` are
  trackable; the data tests skip when the local data is absent.

## D-002 — `Paths` does not create directories on import

- **Plan says:** PLAN §8 lists directories such as `data/splits/` and `scripts/` as part
  of the repository; the earlier `Paths.__post_init__` created them as an import side effect.
- **Actual:** the side effect was removed; each writing script creates the directories it
  needs (`audit_lfw.py`, `build_splits.py`, `audit_duplicates.py`).
- **Reason:** user instruction at the Sprint 0 approval; importing the package must not
  mutate the filesystem.
- **Impact:** none for the current scripts, all of which mkdir before writing.

## D-003 — Cross-partition near-duplicate pairs resolved inside the split function (Gate 1)

- **Decision (user, Gate 1):** treat the 4 cross-partition pairs (#4, #5, #7, #14) as
  duplicates. For each, in the listed order: move the pair's non-train image into
  train, and move one train image of the same identity that is in no flagged pair into
  the vacated partition. Pick with `np.random.default_rng(42)`. Totals stay
  1,823 / 299 / 299 / 602, globally and per identity.
- **Actual:** `apply_duplicate_repair()` in `src/forget_me/data/split.py`, called by
  `build_splits(..., flagged_pairs=...)`. One RNG is created once and consumed in pair
  order; the per-identity partition counts are asserted unchanged before/after. The pair
  list comes from the local `data/duplicates/near.csv` (contains names), so
  regeneration requires that local file.
- **Impact:** `splits.json` SHA-256 changed from `ea3d8e71…` to
  `2659185d412d8868c239ea98246c35c8ecdcd72d9158b220ceac44d7becd3955`; the sidecar,
  the regeneration test and the new same-partition test were updated. No training runs
  exist yet.

## Corrections (not deviations)

- PLAN.md §15 items 3 and 6 were corrected per SPRINTS §3.3: 1911.04933 is
  *Eternal Sunshine of the Spotless Net* (selective forgetting, background only), and
  1912.03817 is *Machine Unlearning* (the SISA system), not *Making AI Forget You*.
  These fix wrong bibliographic metadata; they do not change scope.

## D-004 — Approved Sprint 3 tuning protocol (P25, seed 0 pilot)

- **Status:** approved by the project lead after independent review. The protocol
  was finalized after baseline validation results had been observed, but before
  any unlearning results were produced.
- **Scope:** P25, seed 0, the pilot target and seed from SPRINTS §4.4. The tuned
  configuration is frozen for the full matrix; this entry does not authorize
  final test evaluation.

### Preserved protocol

- **Score (lower is better):**
  `target_rate + |reject_u − reject_r| + |retainF1_u − retainF1_r|`
  where `u` is the unlearned candidate and `r` is the Retrain reference.
- **Retention guard:** retain macro-F1 may drop at most **0.05** below Original.
  `retention_drop = retainF1_Original − retainF1_unlearned`; a candidate passes
  when `retention_drop <= 0.05`.
- **LR grid:** `{1e-3, 3e-3, 1e-2}`.
- **Run epochs:** 10; validation checkpoints are saved at epochs
  `{1, 3, 5, 10}`.
- **Methods:** Fine-tuning, Random Labeling (RL), and SalUn. Fine-tuning selects
  its own LR/epoch setting. RL and SalUn share one LR/epoch pair selected by
  their mean score and the approved joint guard.
- **Nine-run matrix:** three methods × three LRs = 9 training runs, each 10 epochs
  with validation checkpoints at `{1, 3, 5, 10}`.

### Clarifications

- Selection uses **validation data only**. Test images are not loaded or evaluated
  during tuning.
- `F` = the target identity's validation images. `R` = all other selected
  identities' validation images.
- Macro-F1 uses an explicit fixed list of **61 retained class IDs**. The forgotten
  target is excluded from the label list, but all model outputs are kept, so
  predicting the target for a retained image counts as an error.
- Every candidate checkpoint gets its own threshold, calibrated on **R only**.
  Original and Retrain are calibrated independently.
- Threshold calibration uses the **5th percentile with explicit linear
  interpolation** (`numpy.percentile(..., method="linear")`).
- Retrain rejection uses its own **61-way output** and its own threshold.
- Retention drop is `retainF1_Original − retainF1_unlearned`, using the same R
  and seed. A candidate passes when `drop <= 0.05`.

### Shared RL/SalUn rules

- A shared `(lr, epochs)` pair is eligible only if **both** RL and SalUn pass the
  retention guard.
- If no pair passes, choose the pair minimizing the **worse of the two retention
  drops** (`max(drop_RL, drop_SalUn)`).
- Mark each method that exceeds the guard as **failed**.
- Ties within `1e-12`: fewer epochs, then lower LR.

### Disclosed deviation from PLAN.md

The combined score is a **disclosed deviation from PLAN.md §6.1** ("Do not combine
metrics into one winner score"). It is used **only for hyperparameter selection**
during tuning. It is never a reported result and never a method-ranking score.
Final reporting uses the separate forgetting, retention, reference-similarity,
probe, MIA, and runtime metrics defined in PLAN.md/SPRINTS.md.

### Diagnostics (do not affect selection)

For each model/checkpoint, record:

- its own threshold `tau`;
- median maximum confidence on `R`;
- other-outcome share on `F`;
- per-image prediction agreement with Retrain on `F`, after mapping Retrain
  predictions to the common original class-ID space. The forgotten target remains
  a distinct output.

### Implementation artifacts

- `src/forget_me/unlearning/` — metric, data, method, selection, and checkpoint
  evaluation helpers.
- `scripts/tune_p25_s0.py` — P25/seed-0 tuning driver.
- `tests/test_tuning_protocol.py` — protocol tests, including fixed 61-label
  macro-F1, Retrain mapping, R-only thresholds, guard/fallback, shared-pair
  eligibility/fallback/ties, share-sum, per-image agreement, and the
  test-access guard.

## D-005 — Colab L4 GPU runtime dependency profile (`requirements-colab-l4.txt`)

- **Plan says:** `requirements.txt` pins `torch==2.16.0`, `torchvision==0.29.2`,
  `numpy==2.5.5`, `scikit-learn==1.9.1`, `pillow==12.3.0`, and `pyyaml==6.0.5`
  (resolved on Python 3.13 / Linux CPU). `SPRINTS.md` §3.2 permits preserving a
  GPU host's preinstalled PyTorch and recording exact versions.
- **Actual:** The preinstalled Colab Pro NVIDIA L4 GPU runtime provides
  `torch==2.14.1+cu130` (matching the verified Sprint 3 baseline runs at
  `d9d5cd6`), `torchvision==0.29.1+cu130`, `numpy==2.4.6`, `scikit-learn==1.6.1`,
  `pillow==13.0.0`, and `pyyaml==6.0.5`. Added `requirements-colab-l4.txt` and
  `--runtime-profile colab-l4` so both the notebook and `scripts/tune_p25_s0.py`
  enforce strict six-package verification via `verify_runtime_dependencies()`
  without modifying `requirements.txt` or performing unapproved `pip install`
  substitutions on Colab.
- **Reason:** Tech lead approval (2026-12-26) following Phase 2 / Sprint 3
  Preflight diagnostics; preserves CUDA 13.0 compatibility and aligns `torch`
  with the verified baseline checkpoints (`d9d5cd6`).
- **Impact:** Local CPU tests continue using `--runtime-profile local`
  (`requirements.txt`); Colab L4 runs record `runtime_profile: "colab-l4"` and
  exact full build strings in `run_manifest.json`.
