# PROGRESS — FORGET ME

Updated: 2026-12-24 · Sprint 0 (Scaffold)

## Done

- Sprint 0 scaffold: repository tree, `README.md`, `.gitignore`, `requirements.txt`,
  `pyproject.toml`, config templates, and the `utils/` helpers (config loading, hashing,
  seeding) required by SPRINTS 0.1–0.4.
- Fixed three blockers found while checking the Sprint 0 acceptance:
  - `PROJECT_ROOT` resolved one level too high (`src/` instead of the repo root), so every
    config path pointed inside `src/configs/...`.
  - `src/forget_me/utils/__init__.py` imported a non-existent `hash_file` from `hashing.py`,
    so `import forget_me` failed.
  - Lint: import order (I001), line length (E501), unnecessary `open(..., "r")` (UP015).
- Added `tests/test_smoke.py` (4 checks: imports/paths, config load, canonical JSON
  determinism, CPU seed reproducibility).

## Next

- Sprint 1 — data audit and splits (`scripts/audit_lfw.py`, `docs/DATA_AUDIT.md`,
  duplicate audit, `targets.json` + `data/splits/splits.json`, split tests,
  `docs/DATA_PROTOCOL.md`), ending at HUMAN GATE 1.

## Open problems / decisions

- `.gitignore` previously ignored `data/manifests/` and `data/splits/` entirely, which would
  have prevented committing `splits.json` / `targets.json` (SPRINTS 1.3, PLAN §8). Those two
  ignores were removed; `data/raw/` stays ignored.
- The workspace `.venv` was created with `uv` and has no `pip`; README now documents
  `uv pip install ...` as the alternative.
- No commits exist yet (repository has zero commits). SPRINTS 10 asks for a `sprint-N` branch
  commit per passing task and a merge only after review; no commit was made because none was
  explicitly requested.

## Commands run (real output)

```
.venv/Scripts/ruff.exe check .                       -> All checks passed!
.venv/Scripts/python.exe -m pytest -q                -> 4 passed
uv pip install -e . --python .venv/Scripts/python.exe -> installed forget-me==0.1.0
.venv/Scripts/python.exe -c "import torch, sklearn"  -> torch 2.16.0+cpu, sklearn 1.9.1
```

Environment: Windows, Python 3.13.5 (venv), CPU-only PyTorch. No GPU, no dataset download yet.