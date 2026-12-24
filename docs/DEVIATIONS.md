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