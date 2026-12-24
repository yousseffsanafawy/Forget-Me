# FORGET ME — Sprint Plan for the Coding Agent

Companion to `PLAN.md` (project plan v2.1). Put both files in the repository root: `PLAN.md` and `SPRINTS.md` (this file).
**Where they differ, this file wins** (every difference is listed in section 2).

## 0. Kickoff prompt (paste into the CLI)

> Read `PLAN.md` and `SPRINTS.md` fully. Read `PROGRESS.md` if it exists. Execute only the next unfinished sprint. Follow the Agent rules. Stop at every HUMAN GATE and wait for my written approval. Before writing code, tell me which sprint you are on and list its tasks.

## 1. Agent rules

1. One sprint at a time, in order. Do not start work from a later sprint.
2. If something is not specified in `SPRINTS.md` or `PLAN.md`, ask. Do not invent data thresholds, metrics or hyperparameters.
3. Test images are read only by `scripts/evaluate_runs.py` in Sprint 4. No other code may load them.
4. Never type a result by hand. Every number in a table, the demo, the report or the slides comes from a saved run file.
5. Never overwrite a finished run. A changed config or commit makes a new run ID.
6. Never commit images, weights, embeddings, checkpoints or absolute local paths.
7. No new dependency without asking.
8. A task is done only when its acceptance check has been run and its output shown. If a check fails, fix it or report it; do not weaken the check.
9. After each task, update `PROGRESS.md`: done, next, open problems, commands run. A new session resumes from it.
10. Commit after each passing task on a branch `sprint-N`. Merge to `main` only after a team member approves.
11. At the end of each sprint write `docs/explain/sprint-N.md` (one page, plain language: what was built, why, three likely discussion questions with answers).

## 2. Frozen decisions

The team approves this table at Gate 1. After that, changes go in `docs/DEVIATIONS.md` and affected runs are repeated.

| # | Decision | Value | Differs from v2.1? |
|---|---|---|---|
| D1 | Model identities | Everyone with 20+ images: **62 identities, 3,023 images** | Yes. v2.1 prefers 100+, which leaves only 5 identities |
| D2 | Forget targets | 5 identities chosen from the 50+ group (12 exist), excluding the largest (George W. Bush, 530 images): `np.random.default_rng(42).choice(sorted_names_of_the_other_11, 5, replace=False)`. Expected, in this order: P25, P21, P24, P05, P58. The first is the pilot target | Makes v2.1 exact |
| D3 | Split per identity | 60% train / 10% validation / 10% probe / 20% test | Yes (was 60/20/20). The linear probe needs its own images |
| D4 | Retrain head | K−1 = 61 outputs (as v2.1) | No |
| D5 | Batch size | 32; if out of memory 16, then 8. **Never 1** (BatchNorm breaks) | Yes. v2.1 §11 says 1 |
| D6 | Seeds | Split seed 42. Training seeds 0, 1, 2 | Makes v2.1 exact |
| D7 | MIA | Run it, label it **exploratory** | Makes v2.1 exact |
| D8 | Out of scope | Controller, SCRUB, MUFAC, RULER, extra architectures | No |

Counts for D1 (20+: 62 / 3,023; 50+: 12 / 1,560; 100+: 5 / 1,140) were computed from the `lfw-names.txt` list in a [third-party GitHub mirror](https://github.com/charlesreid1/in-your-face/blob/master/data/lfw-names.txt), whose totals match LFW (5,749 people, 13,233 images). Sprint 1 recounts them from the downloaded images and stops if they differ.

## 3. Resources

### 3.1 Compute and data

- One CUDA GPU (free Colab or Kaggle is enough to try). CPU is for tests only.
- Keep at least 10 GB free for data and checkpoints. The full matrix saves 63 ResNet-18 checkpoints.
- On Colab or Kaggle, save `artifacts/` to persistent storage after every run.
- Data: LFW funneled, downloaded by `fetch_lfw_people(data_home="data/raw", funneled=True, download_if_missing=True)`. scikit-learn verifies the archive checksum.
- Weights: `torchvision.models.ResNet18_Weights.IMAGENET1K_V1` (file `resnet18-f37072fd.pth`).

### 3.2 `requirements.txt` (Python 3.12 or 3.13)

```text
torch==2.16.0
torchvision==0.29.2
scikit-learn==1.9.1
numpy==2.5.5
pandas==3.1.2
pillow==12.3.0
imagehash==5.0.3
pyyaml==6.0.5
matplotlib==3.11.2
gradio==6.34.0
pytest==9.2.0
ruff==0.17.8
```

These versions resolved together with pip on Python 3.13, Linux. If the GPU host has its own preinstalled torch, keep it and record the version.

### 3.3 Code and papers

| Resource | Used in | Use it for |
|---|---|---|
| [SalUn paper](https://arxiv.org/abs/2310.12508) | Sprint 3 | Method and Random Labeling objective |
| [Official SalUn code](https://github.com/OPTML-Group/Unlearn-Saliency), commit `a6e89fd17ff737c24c6aa16c9574469a234ffd91` (MIT) | Sprint 3 | `Classification/generate_mask.py`, `Classification/unlearn/RL.py` |
| [LFW paper](https://people.cs.umass.edu/~elm/papers/lfw.pdf) | Sprint 1 | Dataset description |
| [ResNet](https://arxiv.org/abs/1512.03385) | Sprint 2 | Architecture |
| [Membership inference, Shokri et al.](https://arxiv.org/abs/1610.05820) | Sprint 4 | MIA background (we use a simpler confidence attack) |
| [Forgetting Personal Identities in Facial Recognition](https://arxiv.org/abs/2311.02240) and [code](https://github.com/ndb796/MachineUnlearning) | Report | Closest related work |
| [Unlearning Personal Data from a Single Image](https://arxiv.org/abs/2407.12069) and [code](https://github.com/tdemin16/one-shui) | Report | Related work |
| [Survey](https://arxiv.org/abs/2209.02299) | Report | Taxonomy |
| [SCRUB](https://arxiv.org/abs/2302.09880) and [code](https://github.com/Meghdad92/SCRUB) | Report | Future work |
| [Selective Forgetting, Golatkar et al.](https://arxiv.org/abs/1911.04933) | Report | Selective forgetting by weight scrubbing |
| [SISA: Machine Unlearning, Bourtoule et al.](https://arxiv.org/abs/1912.03817) | Report | Exact unlearning |
| [Making AI Forget You, Ginart et al.](https://arxiv.org/abs/1907.05012) | Report | Data deletion |

**Fix in `PLAN.md` references:** item 6 gives arXiv 1912.03817 the title of a different paper (the last two rows above are the correct pairs). Item 3 (1911.04933) is about selective forgetting, not the source of the random-label baseline.

## 4. Exact specification

### 4.1 Data

- Image list: scan `data/raw/lfw_home/lfw_funneled/<Name>/*.jpg`. Do not build the manifest from the arrays returned by scikit-learn (they carry no file names).
- Keep folders with 20+ images. Sort names alphabetically: class index 0–61, public ID `P00`–`P61`. Name-to-ID map stays local and git-ignored.
- Crop box `(left=78, top=70, right=172, bottom=195)` (scikit-learn's default face crop, 94×125), pad left and right with black to 125×125, resize to 224×224 (bilinear), ImageNet normalization.
- Train augmentation only: horizontal flip, `RandomResizedCrop(224, scale=(0.85, 1.0))`.
- Split, per identity, over files sorted by name:

```python
import numpy as np

def split_identity(files, rng):
    files = [files[i] for i in rng.permutation(len(files))]
    n = len(files)
    n_test, n_val, n_probe = round(0.2 * n), round(0.1 * n), round(0.1 * n)
    a, b, c = n_test, n_test + n_val, n_test + n_val + n_probe
    return {"test": files[:a], "val": files[a:b], "probe": files[b:c], "train": files[c:]}
```

Use one `rng = np.random.default_rng(42)` and loop over identities in class-index order. Expected totals: train 1,823, validation 299, probe 299, test 602.

- Duplicates: SHA-256 for exact; `imagehash.phash` with Hamming distance ≤ 4 for near. Exact or confirmed near duplicates must end in the same partition. A human reviews the flagged pairs.
- `splits.json` stores relative path, class index, public ID, partition. Its SHA-256 is recorded in every run.

### 4.2 Original and Retrain

| Setting | Value |
|---|---|
| Initialization | ImageNet weights, new linear head, seeded |
| Optimizer | AdamW, lr 1e-4, weight decay 1e-4 |
| Schedule | 15 epochs, cosine |
| Loss | Cross-entropy, class weights ∝ 1/train count, mean weight 1 |
| Checkpoint kept | Best validation macro-F1 |
| Loader | `num_workers=0`, seeded shuffle, never emit a batch of size 1 |

Retrain: same code and settings, target's images removed, 61-way head. Class mapping: `new = old if old < f else old - 1`.

### 4.3 Unlearning (Fine-tuning, RL, SalUn)

- All start from the same Original checkpoint (same seed). Keep the 62-way head.
- SGD, momentum 0.9, weight decay 0, model in `train()` mode.
- Each epoch: forget batches first, then retain batches (Fine-tuning: retain only).
- **Random labels:** for each forget-train image draw one wrong class, `(f + rng.integers(1, 62)) % 62`, once per (target, seed). Save them. RL and SalUn use the same file. This differs from the official code, which redraws per batch and can draw the true class: record it in `docs/DEVIATIONS.md`.
- **SalUn mask** (follows the official code): model in `eval()`, sum gradients of the loss over the forget-train images with true labels, take absolute values, keep the top 50% across **all** parameters, head included.

```python
import torch
import torch.nn.functional as F

def salun_mask(model, forget_loader, keep=0.5, device="cpu"):
    model.eval()
    model.zero_grad()
    for x, y in forget_loader:            # eval transform, true labels
        F.cross_entropy(model(x.to(device)), y.to(device)).backward()
    params = dict(model.named_parameters())
    flat = torch.cat([p.grad.abs().flatten() for p in params.values()])
    chosen = torch.zeros_like(flat, dtype=torch.bool)
    chosen[torch.topk(flat, int(flat.numel() * keep)).indices] = True
    model.zero_grad()
    sizes = [p.numel() for p in params.values()]
    return {n: m.view_as(p) for (n, p), m in zip(params.items(), chosen.split(sizes))}

def masked_step(model, optimizer, x, y, mask=None, theta0=None):
    optimizer.zero_grad()
    F.cross_entropy(model(x), y).backward()
    if mask is not None:
        for n, p in model.named_parameters():
            p.grad *= mask[n]
    optimizer.step()
    if mask is not None:                  # restore unselected weights exactly
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(torch.where(mask[n], p, theta0[n]))
```

`theta0 = {n: p.detach().clone() for n, p in model.named_parameters()}` before the first step. BatchNorm running statistics still update in every method; state this in limitations.

### 4.4 Tuning (pilot target and seed 0 only, then frozen)

- Grid: lr ∈ {1e-3, 3e-3, 1e-2}; run 10 epochs and save validation results at epochs 1, 3, 5, 10.
- RL and SalUn share **one** (lr, epochs) pair, chosen by their mean score. Fine-tuning gets its own.
- Score on validation (lower is better): `target_rate + |reject_u − reject_r| + |retainF1_u − retainF1_r|` (u = unlearned, r = Retrain).
- Guard: retain macro-F1 may drop at most 0.05 below Original. If nothing passes, take the smallest drop and mark the method "failed guard".

### 4.5 Metrics

| Metric | Exact definition |
|---|---|
| Unknown threshold τ | Per model: 5th percentile of max softmax on retain **validation** images |
| Forget outcomes | On target test images: recognized as target (conf ≥ τ) / Unknown (conf < τ) / another identity. Report all three shares. Retrain cannot output the target |
| Retention | On other identities' test images: accuracy, macro accuracy, macro-F1, per-identity accuracy, confusion matrix, rejection rate |
| Agreement with Retrain | Same argmax on retain test images, after dropping column f from 62-way outputs |
| Representation similarity | Linear CKA on the 512 average-pool features of retain test images |
| Linear probe | Standardize features on probe partition; `LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)`, target vs others, fit on probe partition of all identities, evaluate on test partition: ROC-AUC and balanced accuracy |
| MIA (exploratory) | Score = max softmax. Members = target train, non-members = target test. ROC-AUC per target and pooled. Balanced accuracy at a threshold chosen on retain train vs retain validation. Read it as distance from Retrain's value |
| Time | Wall-clock with `torch.cuda.synchronize()`; excludes loading and validation; SalUn mask time reported separately and in total |

Report every target and seed, then mean ± standard deviation. No combined score.

### 4.6 Run files

`artifacts/runs/<method>_<targetID>_s<seed>_<confighash8>/` holds `config.yaml`, `meta.json` (git commit, split hash, source checkpoint hash, output checkpoint hash, GPU, versions, seconds, status), `val_metrics.json`, `test_metrics.json` (Sprint 4 only), `model.pt`.

Matrix: per seed, 1 Original + 5 targets × (Retrain + 3 methods) = 21 runs; 3 seeds = **63 runs**. Pilot tuning adds 9.

## 5. Sprints

Sprint order matters; dates do not. Fit them to the discussion date.

### Sprint 0 — Scaffold (no data, no training)

| Task | Output |
|---|---|
| 0.1 Repository tree from `PLAN.md` §8 | folders, `README.md` |
| 0.2 Environment | `requirements.txt`, setup steps in README |
| 0.3 Ignore rules | `.gitignore` covering `data/raw`, `artifacts`, `*.pt`, `*.pth`, name map |
| 0.4 Config loader and seed helper | `utils/config.py`, `utils/reproducibility.py`, `utils/hashing.py` |

**Accept:** `pip install -r requirements.txt` and `pip install -e .` succeed; `pytest -q` and `ruff check .` pass; `git status` shows no data or weights.

### Sprint 1 — Data audit and splits

| Task | Output |
|---|---|
| 1.1 Download LFW and count | `scripts/audit_lfw.py`, `docs/DATA_AUDIT.md`: distribution (min, median, mean, max, histogram), counts at 20+/50+/100+ |
| 1.2 Duplicate audit | exact and near pairs, for human review |
| 1.3 Select targets (D2), build splits | `data/splits/splits.json`, `targets.json` |
| 1.4 Tests | `test_data_manifest.py`, `test_split_isolation.py` |
| 1.5 Source, terms and attribution note | `docs/DATA_PROTOCOL.md` |

**Accept:** totals are 5,749 / 13,233; thresholds give 62, 12, 5 identities; split totals are 1,823 / 299 / 299 / 602; every selected image is in exactly one partition; no exact duplicate crosses partitions; running the split twice gives the same hash.

**HUMAN GATE 1:** approve section 2, the duplicate review and the five targets.

### Sprint 2 — Original, Retrain and validation metrics

| Task | Output |
|---|---|
| 2.1 Dataset class and transforms | `data/dataset.py` (refuses the test partition unless called by the evaluator) |
| 2.2 Model, head mapping, checkpoints | `models/` |
| 2.3 Trainer for Original and Retrain | `scripts/train_original.py`, `train_retrained.py` |
| 2.4 Validation metrics and τ | `evaluation/classification.py`, tested on hand-made examples |
| 2.5 Pilot: first target, seed 0 | two runs |

**Accept:** Original has 62 outputs, Retrain 61; mapping round-trips; a 1-epoch smoke run works on a tiny subset; same seed gives validation macro-F1 within 0.01; run folders match §4.6.
**Stop and ask** if Original validation macro-F1 is below 0.70.

### Sprint 3 — Unlearning methods and pilot

| Task | Output |
|---|---|
| 3.1 Shared interface (`PLAN.md` §5.4, no test argument) | `unlearning/base.py` |
| 3.2 Fine-tuning, RL, SalUn (§4.3) | three modules, `scripts/run_unlearning.py` |
| 3.3 Compare mask and loop with the official code | notes in `docs/DEVIATIONS.md` |
| 3.4 Tuning (§4.4) | 9 runs, frozen `configs/unlearning/*.yaml` |

**Accept:** Original checkpoint hash unchanged after unlearning; mask selects 50% ± 0.1% of parameters; unselected weights equal Original exactly after SalUn; RL with no mask and SalUn with an all-ones mask and the same seed give the same weights (tolerance 1e-6); RL and SalUn read the same random-label file.

**HUMAN GATE 2:** approve the pilot report (validation only) and the frozen configs.

### Sprint 4 — Full matrix and final evaluation

| Task | Output |
|---|---|
| 4.1 Resumable runner for all 63 runs (skips finished ones) | `scripts/run_matrix.py`, run registry |
| 4.2 Probe, similarity, MIA, timing | `evaluation/`, tests on synthetic data |
| 4.3 Freeze: tag `eval-frozen` | git tag |
| 4.4 Evaluate test once per checkpoint | `scripts/evaluate_runs.py` → `test_metrics.json`, `results.csv` |
| 4.5 Tables and plots | `scripts/build_report.py`: forgetting, retention, similarity, probe, MIA, runtime, per target |

**Accept:** 63 completed runs or each missing one explained; `build_report.py` rebuilds every table from run files alone; each table states partition, sample count and aggregation.

**HUMAN GATE 3:** review results before any interpretation is written. Bad results are reported, not retuned.

### Sprint 5 — Demo, report, presentation

| Task | Output |
|---|---|
| 5.1 Gradio, two views (`PLAN.md` §7) | `app/app.py`; live SalUn on the saved Original plus precomputed fallback, clearly labelled |
| 5.2 Report (`PLAN.md` §17) and `LIMITATIONS.md` | `docs/REPORT.md` |
| 5.3 Slides: problem, dataset, architecture, methods, results, "did it really forget?", demo, conclusions | 8–10 slides |
| 5.4 Reproducibility check | fresh clone, setup, tests, app launch, tables rebuilt |
| 5.5 Discussion drill | `docs/explain/QA.md`; every member answers questions on every sprint |

**Accept:** no hard-coded metric; missing results show `Not run`; demo shows public IDs only; the fresh-clone check passes.

## 6. If time runs short

Cut in this order and write it in `LIMITATIONS.md`: MIA → CKA → linear probe → seeds 1 and 2 → targets 4 and 5. Never cut Retrain, the retention metrics or the split tests.

## 7. Claims

Allowed: "closer to / further from Retrain under this protocol". Not allowed: "completely deleted", "legally compliant", "a new unlearning algorithm".
