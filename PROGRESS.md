# PROGRESS — FORGET ME

## Experiment 01 — P25 validation pilot

The [reviewed validation snapshot](results/01_p25_seed0_validation/README.md)
links the pilot settings, aggregate measurements and original charts from
the official seed-0 session at revision `8e5e447`. The GPU smoke check and
validation pilot completed. The local review verified the transfer digests,
candidate scores, joint selection and retention guard from the saved records.

Pending Human Gate 2, review the proposed settings and freeze the approved
configurations before the multi-target study. Keep the repaired split fixed.
The evaluation freeze and first test access remain separate, later steps.

## P25 tuning infrastructure on `phase2`

- The offline Colab notebook and runner share dependency checks and separate
  preparation, smoke and official validation workflows. The runner verifies
  saved checkpoints, tracks timing and resumes from verified completed trials.
- The notebook exports validation tables, redacted events and plots from saved
  records. Synthetic fixtures covered three smoke and 36 official candidates.
- Local checks passed with `.venv/Scripts/python.exe -m pytest -ra --basetemp=.pytest_cache/rev391f49`
  (126 passed, 11 skipped for absent LFW inputs), `.venv/Scripts/ruff.exe check .`
  and `git diff --check`. The 11 data checks passed separately during CPU Colab
  input verification.

## Repository review and local verification

- SalUn now computes its mask on true-label target training samples with deterministic
  preprocessing. Synthetic tests confirm validation independence, matching RL and SalUn
  batches and augmentations, 50% mask density, exact restoration of frozen parameters,
  unchanged Original state and all-ones parity within 1e-6. BatchNorm buffers update.
- Checkpoint agreement compares Original IDs after one Retrain conversion. Shared selection
  applies the 1e-12 tolerance to both the eligible score and fallback drop.
- The P25 seed-0 driver requires CUDA and a fresh output directory. A stubbed run verified
  36 distinct epoch records, one shared label file and protection against overwrites.
- Git status failures now block strict clean-checks. Class weights use the selected training
  subset and normalize inverse counts to mean one. The public hash export resolves.
- Windows, Python 3.13.13, isolated environment with the pins from `requirements.txt`.
  `.venv/Scripts/python.exe -m pytest -ra` returned 75 passed and 11 skipped, up from
  53 passed and 11 skipped at baseline. The skipped checks require local LFW data,
  manifests or splits. `.venv/Scripts/ruff.exe check .` passed. Both `git diff --check`
  and `git diff --cached --check` passed.
- Next step is independent review. GPU compatibility, CUDA determinism and the real
  tuning run remain unverified. This review used synthetic inputs only.

## Done

- Sprint 0 (Scaffold): tree, README, .gitignore, requirements/pyproject, config/hash/seed
  helpers, `tests/test_smoke.py`. Acceptance: pytest 4 passed, ruff clean, editable install.
- Approved Sprint 0 changes applied and committed on `main` (b51ab84): name-redaction
  gitignore policy, `Paths` no longer creates directories on import, PLAN.md §15 citations
  corrected.
- **1.1 LFW download and audit** (`scripts/audit_lfw.py`, `docs/DATA_AUDIT.md`):
  - downloaded `lfw-funneled.tgz` = 243,346,528 bytes (232.1 MiB); extracted dataset
    250,937,116 bytes (239.3 MiB) on disk
  - 13,233 images / 5,749 identities (matches the documented totals; the script stops
    with exit 2 if they ever differ)
  - manifest `data/manifests/images.csv` (local, names) SHA-256
    `8637e21f082fe283218899ccbd9358340939dec8c8a3055a87b49bea6f4ae78a`,
    recorded in `data/manifests/images.csv.sha256` (committed, no names)
  - counts: 20+ → 62 identities / 3,023 images (split 1,823/299/299/602);
    50+ → 12 / 1,560; 100+ → 5 / 1,140
  - **1.2 duplicate audit** (`scripts/audit_duplicates.py`): 0 exact SHA-256 pairs,
    14 near-duplicate pairs at phash Hamming ≤ 4 (12 within a single identity,
    2 cross-identity). Pair lists are local (`data/duplicates/*.csv`, names) with
    committed `.sha256` sidecars; human review is the next step at Gate 1.
- **1.3 split and targets** (`src/forget_me/data/split.py`, `scripts/build_splits.py`):
  62 identities / 3,023 images, totals 1,823 train / 299 val / 299 probe / 602 test
  (exactly the SPRINTS expectation). D2 targets: P25, P21, P24, P05, P58 in that order,
  pilot P25; excluded largest P14; 12 candidates at 50+. `splits.json` SHA-256
  `ea3d8e7142cbca57a1a6f00ea3602aadab01e74ab131e9237b6eae5f779f7216` (committed sidecar,
  pre-repair; the Gate 1 repair below replaced it);
  `targets.json` holds public IDs only. Names appear only in local
  `splits.json` / `name_map.json` (git-ignored).
- **1.4 tests** (`tests/test_data_manifest.py`, `tests/test_split_isolation.py`):
  14 passed with data (4 smoke + 6 manifest + 4 split). With `data/raw` hidden the
  data tests skip (7 passed, 7 skipped, exit 0). `test_split_isolation.py` rebuilds the
  split from `data/raw` and compares it to the committed `splits.json.sha256`.
- **1.5 docs** (`docs/DATA_PROTOCOL.md`, `docs/DEVIATIONS.md`): source/terms/attribution,
  manifest and split schemas, the exact split function, D2 targets, duplicate policy and
  the pending review; D-001/D-002 record the gitignore and `Paths` changes.
- **Gate 1 (approved)** — 4 cross-partition pairs (#4, #5, #7, #14) treated as duplicates
  and resolved by `apply_duplicate_repair()` inside `build_splits`: non-train image → train,
  one unpaired same-identity train image → vacated partition, `np.random.default_rng(42)`
  in pair order. Totals stay 1,823 / 299 / 299 / 602 per identity; new split SHA-256
  `2659185d412d8868c239ea98246c35c8ecdcd72d9158b220ceac44d7becd3955`; 15 tests pass.

## Next

- Sprint 2 is implemented and committed on `sprint-2` (2.1–2.5): dataset/model, trainers,
  metrics/τ, CLIs and `notebooks/pilot_colab.ipynb`. The full 15-epoch pilot was not run
  (no local GPU); the notebook is ready for the user to run on Colab/Kaggle.
- After the user runs the notebook, report the two run folders' `val_metrics.json`, then
  evaluation on the frozen split (SPRINTS 2.4/3). No code change is needed to start.

## Open problems / decisions

- `data/splits/splits.json`, manifests and duplicate reports are git-ignored because their
  paths contain names; only `*.sha256` sidecars and name-free `targets.json` are committed.
  Recorded in `docs/DEVIATIONS.md` (D-001, D-002, D-003).
- Sprint 1 is merged into `main` and pushed (`f902071`). Sprint 2 work is on `sprint-2`
  (`054a58f`, `bb4ab44`, `68727a9`) plus the notebook commit.

## Commands run (real output)

```
.venv/Scripts/python.exe scripts/audit_lfw.py      # after clean re-download
  -> Downloaded LFW funneled archive: 243346528 bytes
  -> images=13233 identities=5749 bytes=250937116
  -> manifest sha256=8637e21f082fe283218899ccbd9358340939dec8c8a3055a87b49bea6f4ae78a
  -> wrote docs/DATA_AUDIT.md            (exit 0)
.venv/Scripts/ruff.exe check scripts/audit_lfw.py  -> All checks passed!
.venv/Scripts/python.exe -m pytest -q              -> 4 passed
.venv/Scripts/ruff.exe check .                     -> All checks passed!
```

Environment: Windows, Python 3.13.5 (uv venv), CPU-only PyTorch. No GPU.

### Latest verification (Sprint 2, 2026-12-24)

```
.venv/Scripts/python.exe scripts/build_splits.py
  -> identities=62 images=3023 totals={'train': 1823, 'val': 299, 'probe': 299, 'test': 602}
  -> repaired cross-partition pairs=4
  -> splits sha256=2659185d412d8868c239ea98246c35c8ecdcd72d9158b220ceac44d7becd3955
.venv/Scripts/ruff.exe check .            -> All checks passed!
.venv/Scripts/python.exe -m pytest -q      -> 22 passed
smoke: train_original --limit 64 --epochs 1; train_retrained --target P25 --limit 64 --epochs 1
  -> artifacts/_smoke/original_P25_s0_<hash>, artifacts/_smoke/retrain_P25_s0_<hash>
  -> meta: num_classes 62/61, split_sha256 2659185d..., status complete
no-near.csv fallback: build_splits.py -> same hash 2659185d..., 4 repairs
```

### Pilot hardening (final requirements, 2026-12-24)

- `train.py`/CLIs accept `--run-id`; `run_id` is excluded from `config.yaml` (so the two
  Original configs are byte-identical) but recorded in `meta.json` together with
  `commit_sha`, `git_dirty` and the split hash.
- Smoke: three folders (`original_P25_s0_rep_a_*`, `original_P25_s0_rep_b_*`,
  `retrain_P25_s0_retrain_*`), identical config hash for the two Originals, macro-F1
  delta 0.0, checkpoint SHA equal, `commit_sha` = `0945ae439d5b` (dirty at the time).
- `notebooks/pilot_colab.ipynb` rewritten: token from Secrets via a per-process Git
  header (never in the URL/config/logs), `git checkout sprint-2` + assert, CUDA/GPU check
  before training, preserves CUDA torch, reports downloaded vs extracted LFW sizes, runs
  the three trainings, compares the Originals, and verifies/persists all three folders.
