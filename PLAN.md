# FORGET ME — Team Research & Engineering Plan

**Project:** FORGET ME: Identity-Level Machine Unlearning for Face Recognition  
**Version:** 2.1 — revised team baseline  
**Date:** 23 December 2026  
**Status:** Approved starting scope; implementation begins with repository setup and dataset audit only. Model training is blocked until the dataset and experiment protocol are frozen.

---

## 0. Executive summary

FORGET ME studies whether a trained face-identification model can reduce the learned influence of one selected identity without fully retraining the model. We will compare practical unlearning methods against a **retrained reference model** trained without the selected identity.

The core experiment uses an approved subset of **Labeled Faces in the Wild (LFW)** and an ImageNet-pretrained **ResNet-18** classifier. The required comparison is:

1. **Original:** trained on all selected identities, including the forget identity.
2. **Retrained reference:** initialized and trained from scratch for the LFW task using retain identities only; its classifier head has K−1 classes.
3. **Fine-tuning:** starts from Original and continues training on retain data only.
4. **Random Labeling (RL):** starts from Original and uses the same randomized forget-label objective as SalUn, but without a saliency mask.
5. **SalUn:** starts from Original and applies the SalUn saliency-mask procedure with the documented forget/retain objective.

We evaluate forgetting, retained-identity performance, similarity to the retrained reference, representation-level identity recoverability, membership-inference signals (if sample feasibility supports a meaningful audit), and computation time.

**Research question:** Which practical unlearning method most closely approaches retraining without the selected identity, while preserving retained-identity performance and reducing computation time?

**Claim boundary:** No experiment here proves that every trace of a person's identity has been erased. Results are evidence under a specific dataset, model, threat model, and evaluation protocol. A low target-class prediction rate alone is not proof of forgetting.

---

## 1. Scope and deliverables

### 1.1 Core scope — required

- Audit LFW before selecting a subset or training any model.
- Create a reproducible manifest and fixed train/validation/test split.
- Train Original and target-specific Retrained reference models.
- Implement Fine-tuning, Random Labeling, and SalUn.
- Evaluate forgetting and retention separately.
- Compare models using a consistent retained-class mapping.
- Run a linear-probe representation audit if independent probe samples are feasible.
- Run a confidence-based MIA audit only if the data supports a defensible member/non-member protocol; otherwise report it as infeasible or exploratory, not as a core success claim.
- Measure training and unlearning wall-clock time consistently.
- Build a small local Gradio demo with two main views: **Experiment/Demo** and **Results/Comparison**.
- Provide tests, reproducibility instructions, limitations, and a final report.

### 1.2 Explicitly out of core scope

The following are not required for the core result:

- Adaptive Forgetting Controller.
- SCRUB implementation.
- MUFAC implementation or mixing MUFAC results with LFW results.
- RULER implementation.
- Multiple model architectures.
- Seven-page dashboard or elaborate orchestration framework.
- Composite “forgetting quality” score.
- Complex agent contracts, multi-stage PR bureaucracy, or fixed five-role staffing.

These may be discussed as future work. They must not delay the core experiment.

### 1.3 Non-goals and data boundaries

- No private photos, classmates' images, staff images, or team-member images.
- No scraping or collecting new face photographs.
- No attendance, surveillance, access-control, or production biometric system.
- No uploading face images or embeddings to third-party services.
- No committing raw images, downloaded archives, checkpoints, or model weights.
- No claim of legal compliance, certified deletion, or mathematically guaranteed unlearning.
- No test-set tuning or post-hoc changes to the frozen protocol.

---

## 2. Dataset: LFW audit comes first

### 2.1 Dataset source and task definition

Use LFW through a documented source such as scikit-learn's `fetch_lfw_people`, or another supervisor-approved source/version. Record the source, retrieval date, version, terms/usage notes, preprocessing, and attribution. The commonly reported full dataset contains 13,233 images of 5,749 people; the actual downloaded version and counts must still be verified by the audit script.

**Important:** LFW was introduced primarily as a face-verification benchmark. This project uses a custom **closed-set identity-classification and identity-level forgetting protocol**. Do not describe our split as the original LFW verification protocol.

Before using or redistributing any dataset material, the team must check the terms for the exact source/version and obtain instructor/supervisor approval. Do not redistribute raw face photos. Public repositories should contain code and permitted metadata only.

### 2.2 Mandatory dataset audit — no training yet

Do not begin by loading only `min_faces_per_person=20` and assuming that is the full dataset. First inspect the full available identity/image counts (or obtain authoritative full-source counts), then calculate the effect of candidate thresholds.

The audit must report:

- Total images and identities in the source actually downloaded.
- Per-identity image-count distribution: minimum, median, mean, maximum, and a histogram or count table.
- Number of identities and images retained at thresholds **20+, 50+, and 100+**.
- For each candidate threshold, the feasible train/validation/test counts per identity under the proposed split.
- Exact eligible identity list and excluded identities with reasons.
- Exact duplicate audit using SHA-256.
- Perceptual near-duplicate audit (for example, perceptual hashes), with suspicious pairs reviewed and reported.
- Cross-split duplicate/near-duplicate findings.
- Dataset source/version, preprocessing, and manifest hash.

Do not invent or assume how many identities survive a threshold. The audit result determines feasibility.

### 2.3 Eligibility decision

Preferred target pool: identities with **100 or more usable images**, if enough identities remain. A 50+ threshold may be considered if 100+ leaves too few identities, but the trade-off must be explicit and approved. A 20+ threshold is not automatically acceptable merely because it makes the dataset larger.

For an identity with exactly 50 usable images, a 60/20/20 split yields 30 train, 10 validation, and 10 test images. This arithmetic is illustrative; actual counts and deterministic rounding must be reported by the audit.

Aim for at least five eligible forget identities; ten or more is preferable. If the approved LFW subset cannot support the required independent splits and number of targets, do not silently lower thresholds or weaken the protocol. Ask the supervisor whether to approve a different dataset or clearly label the study as a limited exploratory experiment.

### 2.4 Manifest and privacy

The manifest should contain stable dataset-relative image identifiers, pseudonymous identity IDs, split assignment, and permitted technical metadata. Avoid names and unnecessary personal information. Do not store absolute machine-specific paths in tracked files. Keep raw images local and git-ignored.

---

## 3. Frozen data and experiment protocol

### 3.1 Main split

After the audit and supervisor approval, use a deterministic, stratified **60% train / 20% validation / 20% test** image-level split within each selected identity, subject to minimum-count feasibility and deterministic rounding.

- **Train:** Original model training and unlearning method inputs.
- **Validation:** hyperparameter selection, early stopping (if used), rejection-threshold selection, and any model/method selection.
- **Test:** final evaluation only, after all configurations and thresholds are frozen.

The same manifest and split assignments must be used for every method and comparable run. No image may occur in more than one split. The split seed is fixed and recorded separately from model-training seeds.

This is **image-level separation within identities**: the same identity appears in train, validation, and test. This is necessary to evaluate recognition of held-out images of a trained identity. It is not identity-disjoint evaluation.

### 3.2 Per-target data

For a selected forget identity `f`:

- `D_forget_train`: target-identity images in the training split.
- `D_retain_train`: all other selected training images.
- `D_forget_val` / `D_retain_val`: corresponding validation subsets.
- `D_forget_test` / `D_retain_test`: corresponding test subsets.

Original trains on `D_forget_train ∪ D_retain_train`. Retrained trains only on `D_retain_train`. Each unlearning method starts from the matching Original checkpoint and uses only the permitted training/validation data for that method. Method code must never receive test data.

### 3.3 Separate probe partitions

A linear probe must not be fitted on the final test set. If the dataset has enough images, reserve a disjoint probe support/validation/test protocol from images that are not used to fit or tune the unlearning method. The exact reservation must be decided before training and documented. The same probe samples, probe architecture, and fitting budget must be used for Original, Unlearned, and Retrained representations.

If there are not enough independent images to create a defensible probe protocol, omit the probe or mark it exploratory. Do not silently reuse test images for probe fitting.

### 3.4 Seeds and targets

Keep **split seed** separate from **training seeds**. Start with one target and one training seed for an end-to-end pilot. After the pilot passes, expand to the approved target list and at least three training seeds if compute permits. Repeated seeds do not create additional independent identities; report target-level and seed-level variation separately.

---

## 4. Models and reference comparison

### 4.1 Architecture

Core architecture: ImageNet-pretrained ResNet-18 fine-tuned for the selected LFW identities. Record the exact pretrained weight identifier, framework versions, input dimensions, normalization, optimizer, learning rate, weight decay, batch size, epochs, scheduler, early-stopping rule, hardware, and deterministic settings.

Use the same documented backbone initialization protocol for Original and Retrained. The retrained model is trained from scratch **for the LFW fine-tuning stage**; it is not a randomly initialized ResNet unless that is explicitly selected and applied consistently.

### 4.2 Classifier-head mapping

Let the selected identity set contain K classes.

- Original has a K-class head.
- Fine-tuning, Random Labeling, and SalUn retain the original K-class architecture/head.
- Retrained is initialized and trained with only the K−1 retained classes; its head has K−1 outputs.

Persist a stable mapping from pseudonymous identity IDs to class indices for every checkpoint. When comparing retained-class outputs, map logits/probabilities to the same retained identity order. Never compare raw logits from incompatible head dimensions as if they were directly equivalent.

For forget images, report the Original/Unlearned target-class score and target prediction behavior. Retrained has no target-class logit; report its behavior using a separately defined unknown/rejection evaluation based on retained-class scores and a threshold selected on validation data only. State this asymmetry clearly.

### 4.3 Retrained reference

For every target and training seed, train a fresh reference model using the same documented initialization and training protocol, excluding the target identity from both training data and classifier head. This is an empirical reference, not proof of perfect deletion.

---

## 5. Required unlearning methods

All unlearning methods start from the same corresponding Original checkpoint for the same target and seed. They must not start from Retrained. Save method configs, random seeds, source checkpoint hashes, output checkpoint hashes, and elapsed time.

### 5.1 Fine-tuning on retain data

- Initialize from Original.
- Continue training on `D_retain_train` only.
- Use a predeclared learning rate, epoch budget, and stopping policy.
- Use validation data only for allowed selection/stopping.
- Record elapsed time and all hyperparameters.

This is a simple baseline. It may retain the target's learned influence.

### 5.2 Random Labeling (RL) — exact controlled baseline

Use the random-label forget objective described in the SalUn work as the controlled **unmasked counterpart** of SalUn:

- Start from Original.
- Replace the labels of forget-training examples with reproducibly sampled incorrect/random labels according to the documented SalUn/RL procedure.
- Optimize the forget-set randomized-label loss together with the retain-set classification loss.
- Do **not** compute or apply a saliency mask; updates are not restricted to a selected subset of weights.
- Keep the optimizer, learning-rate schedule, number of epochs/steps, forget and retain batches, loss weights, and random-label sampling procedure identical to SalUn wherever the method definition permits.

This pairing is essential: it makes RL the no-mask control, so the comparison with SalUn can isolate the contribution of saliency-guided weight selection more cleanly. If any setting differs, document it as a controlled deviation and explain why.

Do not implement a generic “assign random labels” routine with a different loss or schedule and call it the SalUn paper's RL baseline.

### 5.3 SalUn

Follow the SalUn paper and official implementation as closely as practical for this ResNet-18/LFW setup:

1. Start from Original.
2. Compute the forget-set saliency information using the paper's gradient-based procedure.
3. Construct a binary weight mask using the documented thresholding rule. The paper discusses median-based thresholding as a practical choice; record the exact rule and selected fraction used in our implementation.
4. Optimize the same forget randomized-label objective plus retain-set classification objective used by the paired RL baseline.
5. Restrict parameter updates to the selected saliency-mask weights according to the paper's implementation.
6. Save the mask/configuration, training metadata, source checkpoint hash, and resulting checkpoint hash.

Document exactly which parameters are eligible for masking (for example, whether the classifier head is included), how gradients are accumulated, the threshold, mask density, optimizer, loss weights, epochs/steps, and any deviations from the paper/reference code. Validate the implementation against the official code where feasible. Do not claim a faithful SalUn reproduction if key steps were changed without disclosure.

### 5.4 Shared method interface

A common interface may resemble:

```python
unlearn(
    original_checkpoint,
    forget_train_data,
    retain_train_data,
    validation_data,
    method_config,
    seed,
    output_dir,
) -> UnlearningRunResult
```

Test data must not be an argument. Each result must record method/version, target ID, seed, source checkpoint, config hash, output checkpoint, elapsed time, validation metrics, warnings, and status.

---

## 6. Evaluation protocol

### 6.1 General rules

- Freeze all model/method configurations and evaluation definitions before final test evaluation.
- Use validation data for hyperparameters, thresholds, and any selection decisions.
- Keep test data out of training, probe fitting, threshold selection, model selection, and controller/agent decisions.
- Report each target and seed, plus aggregate mean and standard deviation where appropriate.
- Report sample counts and evaluation split beside every metric.
- Do not combine metrics into one winner score.

### 6.2 Forgetting effectiveness

On held-out forget-identity images, report:

- Target identity top-1 prediction rate for Original and each unlearned model.
- Target-class confidence/score distribution for Original and unlearned models.
- Unknown/rejection rate using a threshold selected on validation data only.
- Confusion behavior among retained classes for target images.
- Comparison with Retrained using the explicitly defined retained-class/unknown protocol.

A reduction in target-class accuracy alone is insufficient: a model may simply become worse overall.

### 6.3 Retention preservation

On held-out retained-identity images, report:

- Overall retained-set accuracy.
- Macro accuracy and macro-F1 across retained identities.
- Per-identity accuracy.
- Confusion matrix.
- Rejection rate on retained identities under the same validation-calibrated rule.

Macro metrics are important because class imbalance can make overall accuracy misleading.

### 6.4 Similarity to Retrained

Compare each unlearned model with Retrained using complementary measures:

- Retained-class predictive agreement on the same retained images after explicit class-index mapping.
- Difference in retained-set performance.
- Representation similarity on the same retained images, using a predeclared measure such as cosine similarity or CKA.
- Forget-image output behavior using the shared retained-class and rejection interpretation.

Do not compare incompatible raw logits. State the feature layer and exact representation-similarity implementation.

### 6.5 Linear-probe representation audit

Purpose: test whether identity information remains recoverable from frozen representations under a separate, documented probe.

- Extract embeddings from the same named layer for Original, Unlearned, and Retrained.
- Freeze all backbone parameters.
- Fit the same simple linear classifier using the reserved probe-support partition.
- Select probe hyperparameters using the probe-validation partition only.
- Evaluate once on the disjoint probe-test partition.
- Use identical support/query samples and fitting budgets across models.
- Report per-class and macro results, sample counts, and uncertainty where feasible.

The probe measures information recoverability under this probe and sample protocol; it does not prove that all identity information is present or absent. Pretrained visual features may already contain useful face information. If the reserved data is too small, mark the probe exploratory or omit it.

### 6.6 Membership-inference audit (secondary / feasibility-gated)

Membership inference asks whether a queried example was part of model training; it is not the same as identity recognition.

Predeclare a black-box threat model (for example, attacker observes class confidence only). Define member and non-member samples separately for forget and retain identities. Use training examples as members and held-out examples from the same identity distribution as non-members, with no overlap. Apply the same attack score definition to Original, Unlearned, and Retrained where meaningful.

Report:

- ROC-AUC as the primary threshold-free statistic.
- Balanced accuracy and attack advantage at a threshold selected using validation attack data only.
- Member/non-member counts and class/identity composition.
- Results separately for forget and retain groups where feasible.

If sample size or split structure cannot support a defensible attack, report the limitation and omit strong MIA claims. A weak attack does not prove privacy or absence of membership information. Do not use final test data to choose the attack score or threshold.

### 6.7 Efficiency

Measure separately:

- Original training time.
- Retraining time.
- Fine-tuning time.
- Random Labeling time.
- SalUn time, including saliency-mask computation (report mask time separately and total time).

Use the same hardware and timing boundaries for comparable runs. State whether checkpoint loading, data loading, validation, and mask construction are included. Do not compare a method's optimizer time with another method's end-to-end time.

### 6.8 Plots and tables

Provide separate tables/plots for forgetting, retention, reference similarity, probe, MIA (if feasible), and runtime. A forgetting-versus-retention plot is useful, but it must not imply one scalar captures all dimensions. Show per-target results so aggregate averages cannot hide a failure on one identity.

---

## 7. Minimal application

Build a small local Gradio application only after the experiment pipeline works.

### View A — Experiment / Demo

- Project question and dataset/protocol summary.
- Select an eligible pseudonymous identity.
- Select a completed method/run or start an explicitly supported run.
- Show actual status, run ID, seed, method, elapsed time, and checkpoint provenance.
- Clearly distinguish **LIVE RUN** from **PRECOMPUTED RESULT**.

### View B — Results / Comparison

- Original vs Retrained vs Fine-tuning vs RL vs SalUn.
- Forgetting and retention metrics side by side.
- Runtime comparison.
- Probe and MIA panels only when valid results exist.
- Per-target breakdown and limitations.

No metric may be hard-coded. Missing results must display `Not run` or `Unavailable`. Do not display identity names or unnecessary personal information in the demo; use pseudonymous IDs. Never upload images to a remote service.

---

## 8. Repository structure

The team may adapt this structure once during initial scaffolding, but should avoid premature abstraction.

```text
forget-me/
├── README.md
├── PLAN.md
├── pyproject.toml                 # or requirements + lockfile
├── configs/
│   ├── data/lfw.yaml
│   ├── model/resnet18.yaml
│   ├── experiments/baseline.yaml
│   ├── unlearning/
│   │   ├── finetune.yaml
│   │   ├── random_label.yaml
│   │   └── salun.yaml
│   └── evaluation/metrics.yaml
├── data/
│   ├── raw/                        # ignored; local only
│   ├── manifests/                  # permitted metadata only
│   └── splits/                     # permitted split metadata only
├── src/forget_me/
│   ├── data/
│   │   ├── dataset.py
│   │   ├── manifests.py
│   │   └── split.py
│   ├── models/
│   │   ├── resnet.py
│   │   └── checkpoints.py
│   ├── training/
│   │   ├── train.py
│   │   └── retrain.py
│   ├── unlearning/
│   │   ├── base.py
│   │   ├── finetune.py
│   │   ├── random_label.py
│   │   └── salun.py
│   ├── evaluation/
│   │   ├── classification.py
│   │   ├── reference_similarity.py
│   │   ├── linear_probe.py
│   │   ├── membership_inference.py
│   │   └── efficiency.py
│   └── utils/
│       ├── config.py
│       ├── reproducibility.py
│       └── hashing.py
├── scripts/
│   ├── audit_lfw.py
│   ├── prepare_data.py
│   ├── audit_splits.py
│   ├── train_original.py
│   ├── train_retrained.py
│   ├── run_unlearning.py
│   ├── evaluate_runs.py
│   └── build_report.py
├── app/
│   └── app.py
├── tests/
│   ├── test_data_manifest.py
│   ├── test_split_isolation.py
│   ├── test_model_interface.py
│   ├── test_unlearning_interface.py
│   ├── test_metrics.py
│   └── test_artifact_integrity.py
├── artifacts/                      # ignored
│   ├── checkpoints/
│   ├── runs/
│   ├── plots/
│   └── reports/
└── docs/
    ├── DATA_AUDIT.md
    ├── DATA_PROTOCOL.md
    ├── EXPERIMENT_PROTOCOL.md
    ├── METRICS.md
    ├── DECISIONS.md
    ├── DEVIATIONS.md
    └── LIMITATIONS.md
```

### 8.1 Artifact rules

Each run must save its config, run metadata, metrics, logs, checkpoint reference/hash, source-code commit, dataset/split hashes, and completion status. Never overwrite a completed run; create a new run ID when code or configuration changes.

### 8.2 Git rules

Track source code, tests, configs, documentation, and permitted small metadata. Ignore virtual environments, raw/downloaded datasets, caches, checkpoints, weights, generated temporary files, and logs containing local paths. Do not commit raw images or embeddings. Use branches and reviewed merges; do not push directly to protected `main` without team approval.

---

## 9. Team workflow and ownership

Assign owners according to actual team size; roles are responsibilities, not a requirement for five separate people.

- **Data owner:** dataset audit, manifest, duplicate checks, split integrity.
- **Model owner:** ResNet-18, Original, Retrained, class mapping.
- **Unlearning owner(s):** Fine-tuning, RL, SalUn and method verification.
- **Evaluation owner:** metrics, reference comparison, probe, MIA feasibility.
- **Integration/demo owner:** run artifacts, Gradio, report, reproducibility.
- **Project lead:** scope decisions, review, final protocol freeze.

Every task has one directly responsible owner and at least one reviewer. Each contribution must include changed files, commands run, test results, artifacts produced, known limitations, and confirmation that no out-of-scope data/files were changed. Team members must understand and be able to explain the methods they present; AI-generated code is not a substitute for understanding.

---

## 10. Phased execution plan and stop conditions

### Phase 0 — Repository and environment scaffold

**Allowed now. No model training.**

- Create repository and default branch.
- Add `PLAN.md` (this document), README, `.gitignore`, package configuration, and minimal source/test folders.
- Add a reproducible environment setup and a lightweight import/test check.
- Add empty config templates only; do not invent final data thresholds or model hyperparameters.
- Add a data-governance note and a clear `data/raw` ignore rule.

**Deliverables:** clean repository, README setup instructions, `.gitignore`, project skeleton, environment check.  
**Gate 0:** clean git status; no dataset, model, or training artifacts committed; tests/import check passes.

### Phase 1 — LFW dataset audit

- Load/inspect the full available LFW source or obtain verified full-source counts.
- Compute counts at thresholds 20+, 50+, 100+.
- Produce per-identity count distribution and feasible split counts.
- Run exact and perceptual duplicate checks, including potential cross-split pairs.
- Document dataset source/version, terms review, attribution, and preprocessing.
- Recommend the threshold and eligible target pool based on measured evidence.

**Deliverables:** `scripts/audit_lfw.py`, `docs/DATA_AUDIT.md`, audit outputs, and a proposed eligibility decision.  
**Gate 1:** project lead and supervisor approve dataset use, threshold, eligible identities, minimum counts, and feasibility. If the audit fails, stop and revise the dataset/protocol; do not train.

### Phase 2 — Freeze data and experiment protocol

- Generate the final manifest and deterministic 60/20/20 split.
- Generate stable pseudonymous identity IDs and class mappings.
- Run split-isolation and duplicate tests.
- Define separate probe partitions if feasible.
- Define MIA member/non-member protocol or mark MIA exploratory/omitted.
- Freeze split seed, target selection, training seeds, preprocessing, and all evaluation definitions.

**Deliverables:** manifest, split file, hashes, `DATA_PROTOCOL.md`, `EXPERIMENT_PROTOCOL.md`, `DECISIONS.md`, passing tests.  
**Gate 2:** no overlaps/leakage; all selected identities satisfy minimum counts; protocol approved. Only after Gate 2 may model training begin.

### Phase 3 — One-target, one-seed end-to-end pilot

- Train one Original model.
- Train one target-specific Retrained reference with K−1 classes.
- Run Fine-tuning, RL, and SalUn from the same Original checkpoint.
- Generate the first evaluation report and verify class mapping, artifact provenance, and timing.

**Deliverables:** pilot checkpoints, configs, logs, metrics, and a short comparison report.  
**Gate 3:** all runs are valid and reproducible enough for the documented environment; no method accesses test data; RL/SalUn pairing is verified; reference comparison is valid. If this fails, fix the pipeline before scaling.

### Phase 4 — Expand core experiments

- Run the approved target identities and training seeds.
- Keep the split fixed.
- Save each run independently with hashes and configs.
- Monitor compute and record any approved deviations.

**Deliverables:** complete run registry and per-run artifacts.  
**Gate 4:** expected runs are complete or missing runs are explicitly documented; no silent protocol changes.

### Phase 5 — Final evaluation and audits

- Freeze all configs and evaluation code.
- Run final test evaluation once for each completed model.
- Aggregate per-target/per-seed results.
- Run probe and MIA only according to their approved feasibility protocols.
- Generate plots and limitations.

**Deliverables:** metrics tables, plots, `METRICS.md`, final evaluation report.  
**Gate 5:** every metric traces to a run and split; no test leakage; comparisons are correctly mapped; limitations are explicit.

### Phase 6 — Minimal Gradio demo and delivery

- Build the two-view interface from verified saved artifacts.
- Clearly label live versus precomputed runs.
- Add README run instructions and a demo fallback.
- Prepare final report and presentation.

**Deliverables:** working local demo, reproducibility guide, final report, slides, demo script.  
**Gate 6:** no hard-coded metrics; missing results are labelled; clean environment can launch the app; every team member can explain the methods and findings.

---

## 11. Compute and reproducibility rules

- Start with a small pilot before any full experiment matrix.
- Use batch size 1 initially if GPU memory is limited; tune only on validation data and document changes.
- Use `num_workers=0` if the local environment is unstable with multiprocessing.
- Do not run multiple GPU-heavy jobs concurrently on a small GPU.
- Keep hardware, timing boundaries, and comparable configurations consistent.
- Record Python, PyTorch, torchvision, CUDA, OS, GPU, dependency versions, seeds, deterministic settings, config hashes, dataset/split hashes, source commit, and checkpoint hashes.
- If a change affects comparability, rerun affected baselines or report the deviation clearly.
- Never manually edit historical metric files.

---

## 12. Initial experiment matrix

The final matrix depends on the dataset audit and compute budget. The intended target is at least five eligible forget identities and three training seeds, if feasible.

For each target and seed:

- one Original model (shared across methods for that target/seed);
- one Retrained reference;
- one Fine-tuning run;
- one RL run;
- one SalUn run.

Do not start the full matrix before the one-target/one-seed pilot passes. If compute forces a smaller matrix, record exactly what was run and describe the reduced statistical strength. Do not present seeds as independent people/identities.

---

## 13. Risks and mitigations

| Risk | Why it matters | Mitigation |
|---|---|---|
| Too few LFW identities at 50+/100+ | Weak target-level conclusions | Audit first; ask supervisor before changing dataset/threshold. |
| Near-duplicate images across splits | Inflated evaluation | SHA-256 and perceptual-hash audit; inspect suspicious pairs. |
| LFW protocol misunderstood | Invalid benchmark claims | Describe this as custom image-level closed-set identity classification. |
| Retrained head mismatch | Invalid output comparison | K−1 retrained head and explicit shared retained-class mapping. |
| RL differs from SalUn in more than masking | Cannot isolate saliency contribution | Match objective, batches, optimizer, schedule, and random labels. |
| SalUn implementation drift | Method mislabeling | Follow paper/code, pin version, document deviations. |
| Probe data reused improperly | Inflated representation audit | Reserve independent probe partitions before training; omit if infeasible. |
| MIA sample size too small | Unstable privacy claims | ROC-AUC, counts, explicit threat model; omit strong claims if infeasible. |
| Compute limits | Incomplete experiment matrix | One-target pilot, then expand; report actual runs. |
| Raw images/weights committed | Privacy, size, and licensing risk | `.gitignore`, repository audit, metadata-only tracking. |

---

## 14. Minimum automated tests

### Data

- Manifest entries are unique and resolvable.
- Every selected image has exactly one split assignment.
- No exact duplicate crosses splits.
- Identity counts meet frozen minimums.
- Class mapping is stable and reversible.

### Models and methods

- Model output dimensions match the class mapping.
- Retrained head has K−1 outputs for a target-specific run.
- Every unlearning method loads the correct Original checkpoint.
- Original checkpoint is not modified in place.
- RL has no saliency mask; SalUn applies the saved mask.
- Method APIs do not accept test data.

### Evaluation and artifacts

- Metric calculations are tested on small known examples.
- Retained-class mapping is consistent.
- Threshold selection reads validation data only.
- Probe fit/validation/test partitions are disjoint.
- Run metadata contains config, source checkpoint, split hash, seed, and output checkpoint.
- Missing/failed artifacts are not displayed as successful results.

---

## 15. Research references and implementation links

Read primary sources before implementing a method. Record exact paper version, publication status, code commit/tag, and any adaptation in the final report.

1. **LFW dataset paper:** Huang et al., *Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments*.  
   https://people.cs.umass.edu/~elm/papers/lfw.pdf
2. **SalUn:** *SalUn: Empowering Machine Unlearning via Gradient-Based Weight Saliency* (ICLR 2024).  
   Paper: https://arxiv.org/abs/2310.12508  
   ICLR proceedings: https://proceedings.iclr.cc/paper_files/paper/2024/hash/ec4d2e436794d1bf55ca83f5ebb31887-Abstract-Conference.html  
   Official implementation: https://github.com/OPTML-Group/Unlearn-Saliency
3. **Selective forgetting (background only — not the source of the random-label baseline):** *Eternal Sunshine of the Spotless Net: Selective Forgetting in Deep Networks* (Golatkar et al.).  
   https://arxiv.org/abs/1911.04933
4. **Membership inference:** Shokri et al., *Membership Inference Attacks Against Machine Learning Models*.  
   https://arxiv.org/abs/1610.05820
5. **ResNet:** He et al., *Deep Residual Learning for Image Recognition*.  
   https://arxiv.org/abs/1512.03385
6. **Machine Unlearning (the SISA system):** *Machine Unlearning* (Bourtoule et al.).  
   https://arxiv.org/abs/1912.03817
7. **SCRUB:** *Towards Unbounded Machine Unlearning*. Optional related work; not a core implementation requirement.  
   https://arxiv.org/abs/2302.09880
8. **Identity-focused related work / MUFAC:** *Forgetting Personal Identities in Facial Recognition*. This work uses identity annotations in an age-estimation setting; it is useful related work, but it is not a drop-in replacement for LFW identity classification.  
   Paper: https://arxiv.org/abs/2311.02240  
   Code: https://github.com/ndb796/MachineUnlearning  
   Dataset card: https://huggingface.co/datasets/Dasool/MUFAC
9. **One-Shot Unlearning of Personal Identities:** related work, not a required implementation.  
   https://arxiv.org/abs/2407.12069
10. **Machine-unlearning survey:** background taxonomy; verify the exact version and bibliographic details when citing.  
    https://arxiv.org/abs/2209.02299

Do not claim a paper's method transfers unchanged to this LFW/ResNet-18 experiment. Explain adaptations and limitations.

---

## 16. Decisions to freeze before training

The project lead, data owner, and supervisor (where required) must approve and record:

- Exact LFW source/version and usage/attribution review.
- Eligibility threshold and minimum per-split counts.
- Exact selected identity IDs and deterministic selection rule.
- 60/20/20 split seed and rounding policy.
- Duplicate/near-duplicate handling policy.
- Probe partition feasibility and exact protocol, or explicit omission.
- MIA threat model and sample protocol, or explicit exploratory/omitted status.
- Input size, preprocessing, pretrained ResNet-18 weights.
- Optimizer, LR, batch size, epochs, scheduler, stopping rule.
- RL label-sampling rule, loss weights, optimizer, and schedule.
- SalUn saliency calculation, threshold, mask density, eligible parameters, and deviations.
- Training seeds and target list.
- Evaluation metrics, shared class mapping, rejection-threshold procedure.
- Runtime measurement boundaries and hardware.

Any later change must be logged in `docs/DEVIATIONS.md`; affected comparable runs must be repeated. Never silently change the test protocol after viewing results.

---

## 17. Final report outline

1. Abstract and research question.
2. Motivation and related work.
3. LFW source, audit, terms/attribution, and custom split protocol.
4. ResNet-18 training and class mapping.
5. Original and retrained reference definitions.
6. Fine-tuning, RL, and SalUn methods, including deviations.
7. Evaluation protocol and threat models.
8. Results: forgetting, retention, reference similarity, probe, MIA (if feasible), and efficiency.
9. Per-target variability and limitations.
10. Minimal application/demo.
11. Conclusion and future work.
12. References and reproducibility appendix.

Every table/figure must state split, sample count, and aggregation rule.

---

## 18. Final project statement

FORGET ME is a controlled experimental study of identity-level machine unlearning. It compares Fine-tuning, a randomized-label baseline, and SalUn against a target-excluded retrained reference; measures forgetting, retained-identity performance, representation recoverability, membership-inference signals where feasible, and computation time; and presents the measured evidence through a small local research demo.

The project contribution is a reproducible comparative study and audit workflow—not a guarantee of complete deletion and not an unsupported claim of a new unlearning algorithm.

> When a person asks an AI model to forget their identity, how close can practical machine unlearning get to a model trained without that identity, and what evidence can we provide?
