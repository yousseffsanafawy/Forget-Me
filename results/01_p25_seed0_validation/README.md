# Experiment 01 · P25 unlearning pilot

**Validation only · Seed 0 · 9 trials · 36 checkpoints**

How much does each update change recognition of P25 while preserving performance
on the other identities? The pilot uses 6 target images for forgetting and
293 retained images for macro-F1. One target image moves a rate by 16.67
percentage points. Each row below describes a single model on the same validation split.

## Reference models and pilot selections

| Model | Learning rate | Epoch | Retained macro-F1 | Accepted as P25 | Unknown | Other identity |
|---|---:|---:|---:|---:|---:|---:|
| Original | — | — | 87.30% | 6/6 | 0/6 | 0/6 |
| Retrain | — | — | 89.38% | 0/6 | 2/6 | 4/6 |
| Fine-tuning | 0.01 | 5 | 91.59% | 0/6 | 3/6 | 3/6 |
| Random Labeling | 0.01 | 3 | 83.75% | 0/6 | 1/6 | 5/6 |
| SalUn | 0.01 | 3 | 89.88% | 0/6 | 2/6 | 4/6 |

Each model calibrates its own rejection threshold on retained validation images.
Retrain has no P25 output. Matching its rejection count does not establish
matching predictions or erasure of the identity.

Fine-tuning selects its own setting. Random Labeling and SalUn share a setting
to isolate the effect of the mask. The retention guard requires macro-F1 of at
least 82.30%. Of 36 checkpoints,
34 passed. See the [selection protocol](../../docs/DEVIATIONS.md)
and [all validation measurements](validation.csv). The selected column identifies
the pilot choices. Approval to freeze them is a separate decision.

## Validation trajectories

Each line follows one method and learning rate across the saved epochs.
Several target recognition curves overlap at zero.

![Accepted target predictions by epoch](graphs/target_recognition_rate.png)

![Retained macro-F1 with the Retrain reference and retention guard](graphs/retention_macro_f1.png)

<details>
<summary>Rejection and other identities</summary>

The horizontal dashed line in the rejection plot marks Retrain.
Together, accepted target predictions, rejection and other identities cover all target images.

![Unknown share among target images](graphs/rejection_rate.png)

![Share assigned to other identities](graphs/other_identity_share.png)

</details>

<details>
<summary>Learning rates and computation time</summary>

The rate comparison uses the last saved epoch (10) for every trial.
The timing bars cover all 10 epochs, including mask construction.
The CSV lists cumulative compute at each checkpoint. Data staging, validation
and saving are excluded from compute time.

![Final saved epoch by learning rate](graphs/lr_comparison.png)

![Compute time per trial](graphs/runtime_comparison.png)

![Mask generation and update time](graphs/salun_mask_time.png)

</details>

## Reproduction

- [Tuning notebook](../../notebooks/tuning_p25_colab.ipynb) and [runner](../../scripts/tune_p25_s0.py)
- Source revision `8e5e447d0c7c68721bb4058dec0a130b6ea4be68` on NVIDIA L4
- [Repaired split checksum](../../data/splits/splits.json.sha256)
- Candidate file SHA-256 `fea70cae3e9e3838568428505c5d83bf968f5af8d289f4329921da3cf8e08aad`
- Selection file SHA-256 `71e7c789c13b3b80c104019046d8c402c7938a5a7c0cb04d08becf4693ca65a1`

The plots are the original session exports. The CSV contains aggregate metrics
and timings from the verified session. Model weights, raw data, per-image
predictions, private paths and notebook outputs remain outside this snapshot.
No probe or test results are included.
