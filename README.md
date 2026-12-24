# FORGET ME — Identity-Level Machine Unlearning for Face Recognition

Research project: how close can a practical unlearning method get to a model retrained
without one selected identity, while keeping retained-identity performance and costing less time?

**Read in this order**
1. `PLAN.md` — project plan v2.1 (scope, LFW audit, frozen protocol, phases, gates).
2. `SPRINTS.md` — sprint plan for the coding agent. **Where the two differ, this file wins.**
3. `PROGRESS.md` — running status: what is done, what is next, open problems.

> **Claim boundary (PLAN §0).** Results are evidence under a specific dataset, model, threat
> model and evaluation protocol. No experiment here proves that every trace of a person's
> identity has been erased, and no target-class prediction rate alone is proof of forgetting.

## Status

Sprint 0 (Scaffold) is complete — see `PROGRESS.md`. Next: Sprint 1 (LFW audit and splits),
which ends at HUMAN GATE 1.

> Sprint 0 fixes: `PROJECT_ROOT` resolved one level too high (configs were looked up under
> `src/`), `utils/__init__.py` exported a non-existent `hash_file`, and three lint errors
> (import order, E501, unnecessary `open` mode). All four smoke checks pass; `ruff check .`
> is clean.

## Repository layout

```text
forget-me/
├── PLAN.md, SPRINTS.md, PROGRESS.md
├── README.md, pyproject.toml, requirements.txt, .gitignore
├── configs/                  # structural templates; numeric values frozen at gates, not here
│   ├── data/lfw.yaml
│   ├── model/resnet18.yaml
│   └── evaluation/metrics.yaml
├── data/
│   ├── raw/                  # local only, git-ignored (LFW funneled images)
│   ├── manifests/            # permitted metadata only (pseudonymous IDs)
│   └── splits/               # permitted split metadata only
├── src/forget_me/
│   ├── data/                 # Sprint 1+
│   ├── models/               # Sprint 2+
│   ├── training/             # Sprint 2+
│   ├── unlearning/           # Sprint 3+
│   ├── evaluation/           # Sprint 2/3+
│   └── utils/                # config, reproducibility, hashing
├── scripts/                  # Sprint 1+
├── app/                      # Sprint 5
├── tests/
├── artifacts/                # git-ignored: checkpoints, runs, plots, reports
└── docs/                     # DATA_AUDIT, DATA_PROTOCOL, EXPERIMENT_PROTOCOL,
                             # METRICS, DECISIONS, DEVIATIONS, LIMITATIONS, explain/
```

## Setup

Python 3.12 or 3.13 (the pinned set was resolved on 3.13 / Linux). If the GPU host already
has a working PyTorch, keep it and record its version instead of reinstalling (SPRINTS 3.2).

```bash
git clone <repo> Forget-Me
cd Forget-Me

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
pip install -e .

pytest -q
ruff check .
```

> The `.venv` in this workspace was created with `uv`, which does not install `pip`.
> If `pip: command not found` appears, use `uv pip install -r requirements.txt` and
> `uv pip install -e .` instead (or recreate the venv with `python -m venv`).

## Rules for everyone working in this repo

- Never commit raw images, embeddings, checkpoints or weights (`.gitignore` enforces it).
- No new dependency without asking.
- Never type a result by hand: every number in a table, the demo or the report comes from a saved run file.
- Never overwrite a finished run. A changed config or commit gets a new run ID.
- Test images are read only by `scripts/evaluate_runs.py` (SPRINTS §1.3). No other code may load them.
- Stop at every HUMAN GATE and wait for written approval before continuing.
- One sprint at a time, in order.

## Data

LFW is downloaded locally by scikit-learn (`fetch_lfw_people(data_home="data/raw", funneled=True,
download_if_missing=True)`). Raw images and downloaded archives stay local and are git-ignored.
Public repositories contain code and permitted metadata only (pseudonymous IDs such as `P00`–`P61`).

## Sprints

Sprint 0 scaffold → 1 LFW audit and splits → 2 Original/Retrain + validation metrics →
3 unlearning methods and pilot → 4 full matrix and final evaluation → 5 demo, report, presentation.
Full task lists, acceptance checks and the time-cut order are in `SPRINTS.md`.
