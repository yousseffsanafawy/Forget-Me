# Sprint 0 — Scaffold (explain sheet)

**What was built.** A runnable repository skeleton: `PLAN.md`/`SPRINTS.md`/`PROGRESS.md`,
`README.md`, `.gitignore`, pinned `requirements.txt`/`pyproject.toml`, config templates,
and the `utils/` helpers (config loading, SHA-256/canonical JSON hashing, seeding with the
split seed kept separate from training seeds). `tests/test_smoke.py` checks the public
imports, that a known config loads, canonical JSON stability, and CPU seed reproducibility.

**Why.** Before any model exists, the project needs fixed paths, stable hashes and a clean
git boundary: no data, weights or local paths in the repository, and a way to prove that a
config resolves to the right file. The first pass had a real bug — `PROJECT_ROOT` was one
level too high, so every config lookup failed — plus an import that re-exported a
non-existent function. Both are fixed and covered by tests.

**Three likely discussion questions**

1. *Why does the root path matter so much?* Because every later script, run folder and hash
   depends on it. A path that works from one working directory but not another makes
   results irreproducible; the fix is derived from the file location and proven by a test
   that opens a real config file.
2. *Why are some metadata files ignored but their hashes committed?* Because paths in
   `splits.json` and the manifests contain person names. Committing the SHA-256 lets anyone
   verify the file is unchanged without exposing who is in it.
3. *What do the smoke tests actually prove?* Only that the package imports, configs load,
   JSON hashing is stable and seeding is reproducible on CPU. They say nothing about data
   correctness or model quality — those arrive with Sprints 1 and 2.