# PROGRESS — FORGET ME

Updated: 2026-12-24 · Sprint 1 · tasks 1.1–1.5 done, HUMAN GATE 1 pending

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
  `ea3d8e7142cbca57a1a6f00ea3602aadab01e74ab131e9237b6eae5f779f7216` (committed sidecar);
  `targets.json` holds public IDs only. Names appear only in local
  `splits.json` / `name_map.json` (git-ignored).
- **1.4 tests** (`tests/test_data_manifest.py`, `tests/test_split_isolation.py`):
  14 passed with data (4 smoke + 6 manifest + 4 split). With `data/raw` hidden the
  data tests skip (7 passed, 7 skipped, exit 0). `test_split_isolation.py` rebuilds the
  split from `data/raw` and compares it to the committed `splits.json.sha256`.
- **1.5 docs** (`docs/DATA_PROTOCOL.md`, `docs/DEVIATIONS.md`): source/terms/attribution,
  manifest and split schemas, the exact split function, D2 targets, duplicate policy and
  the pending review; D-001/D-002 record the gitignore and `Paths` changes.

## Next

- HUMAN GATE 1: review the §2 frozen decisions, the 14 duplicate pairs (local
  `data/duplicates/near.csv`), and the five targets. If near pairs are confirmed as
  duplicates, the split is re-based, re-hashed and recommitted before Sprint 2.
- Sprint 2 (Original/Retrain + validation metrics) starts only after Gate 1 approval.

## Open problems / decisions

- `data/splits/splits.json`, manifests and duplicate reports are git-ignored because their
  paths contain names; only `*.sha256` sidecars and name-free `targets.json` are committed.
  Recorded in `docs/DEVIATIONS.md` (to be written with 1.5).
- No commits exist on `sprint-1` yet; the initial Sprint 0 work is on `main`
  (`55546ae`, plus the approved-changes commit `b51ab84`).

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