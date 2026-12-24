# DATA PROTOCOL — LFW funneled → closed-set identity classification

Status: frozen for training, subject only to the duplicate review at Gate 1 (§6).

## 1. What this dataset is, and is not

LFW (Labeled Faces in the Wild) was introduced as a face-**verification** benchmark.
This project uses a custom **image-level, closed-set identity-classification** protocol:
62 identities (20+ images each), with every identity present in train, validation,
probe and test partitions. It is **not** identity-disjoint and it is **not** the original
LFW verification protocol. Any write-up must say this explicitly.

## 2. Source, terms and attribution

- Download: scikit-learn `fetch_lfw_people(data_home="data/raw", funneled=True,
  download_if_missing=True)`; archive `lfw-funneled.tgz` (figshare file 5976015,
  SHA-256 `b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a`),
  extracted to `data/raw/lfw_home/lfw_funneled/<Name>/`.
- First download: 243,346,528-byte archive; 250,937,116 bytes extracted
  (13,233 images, 5,749 identities). scikit-learn deletes the tarball after extraction.
- Paper: Huang et al., *Labeled Faces in the Wild: A Database for Studying Face
  Recognition in Uncontrolled Environments* (linked in PLAN.md §15.1).
- Terms: LFW is a publicly available research dataset. This repository contains **no
  raw images** and does not redistribute them. The instructor/supervisor approval
  required by PLAN §2.1 must be on file before training begins.
- Attribution: LFW (Huang et al.); scikit-learn for the download/extract;
  figshare for the archived copy.

## 3. Manifest, splits and privacy

Local-only files (contain person names in paths):

| File | Contents |
|---|---|
| `data/manifests/images.csv` | `relative_path, identity, sha256, phash, width, height, bytes` |
| `data/splits/splits.json` | classes (name, class index, public ID, count) and samples (path, class index, public ID, partition) |
| `data/splits/name_map.json` | public ID ↔ name, class index |
| `data/duplicates/exact.csv`, `near.csv` | flagged pairs and their hashes/distances |

Committed files (no names):

| File | Contents |
|---|---|
| `data/manifests/images.csv.sha256` | SHA-256 of the manifest |
| `data/splits/splits.json.sha256` | SHA-256 of the split |
| `data/splits/targets.json` | D2 targets by public ID (`P##`) only |
| `data/duplicates/*.sha256` | SHA-256 of each pair list |

**Rule:** no file containing person names is committed. Hashes are committed so integrity
can be checked without exposing identities. `targets.json` is public-ID-only by construction.

## 4. Split rule (exact)

`src/forget_me/data/split.py::split_identity` is the SPRINTS §4.1 function, unchanged:

```python
def split_identity(files, rng):
    files = [files[i] for i in rng.permutation(len(files))]
    n = len(files)
    n_test, n_val, n_probe = round(0.2 * n), round(0.1 * n), round(0.1 * n)
    a, b, c = n_test, n_test + n_val, n_test + n_val + n_probe
    return {"test": files[:a], "val": files[a:b], "probe": files[b:c], "train": files[c:]}
```

- One `rng = np.random.default_rng(42)`, reused while looping identities in class-index
  order (sorted names, 20+ images); each identity's files are sorted before the permutation.
- Python `round()` (banker's rounding) exactly as written in the plan.
- Result for the 62-identity / 3,023-image subset: 1,823 train / 299 val / 299 probe /
  602 test.
- `splits.json` is serialised deterministically (indent 2, `\n` line endings, trailing
  newline). Rebuilding it from `data/raw` must reproduce the committed SHA-256 in
  `data/splits/splits.json.sha256`; `tests/test_split_isolation.py` checks this.

## 5. Targets (D2)

- 50+ group: 12 identities / 1,560 images. The largest (P14, 530 images) is excluded.
- `np.random.default_rng(42).choice(sorted other 11, 5, replace=False)` →
  **P25, P21, P24, P05, P58** in that order; pilot target **P25**.
- `targets.json` records public IDs only. The name ↔ public-ID map is local.

## 6. Duplicates

- Exact: identical SHA-256. Near: `imagehash.phash` (64-bit) with Hamming distance ≤ 4.
- Audit result (13,233 images): **0 exact pairs**, **14 near pairs** (12 within one
  identity, 2 cross-identity). Four of the 14 pairs cross partitions (all within a
  single identity). The pair identities are in the local `data/duplicates/near.csv`
  only.
- Rule from SPRINTS §1.2/§4.1: exact or **confirmed** near duplicates must end in the
  same partition. Flagged pairs are for human review.
- Status at Gate 1: the 4 cross-partition pairs (#4, #5, #7, #14) were confirmed as
  duplicates. `apply_duplicate_repair()` implements the agreed rule inside the split
  function: for each pair in order, move the non-train image into train, then move one
  train image of the same identity that is in no flagged pair into the vacated partition
  (`np.random.default_rng(42)`, one RNG reused). Per-identity partition totals are
  asserted unchanged; the global totals stay 1,823 / 299 / 299 / 602. The regenerated
  `splits.json` SHA-256 is `2659185d412d8868c239ea98246c35c8ecdcd72d9158b220ceac44d7becd3955`
  (see `data/splits/splits.json.sha256`). Regeneration requires the local
  `data/duplicates/near.csv` because the pair list contains names.

## 7. Preprocessing (for the record; implementation in Sprint 2)

Crop box `(78, 70, 172, 195)` (94×125), pad left/right with black to 125×125, resize to
224×224 (bilinear), ImageNet normalization. Training augmentation only: horizontal flip
and `RandomResizedCrop(224, scale=(0.85, 1.0))`. No augmentation at evaluation.
The audit measures the raw files; this pipeline is implemented by the data module in
Sprint 2 and is not applied by the audit.

## 8. Regeneration and checks

```bash
python scripts/audit_lfw.py         # download (if needed), write manifest + DATA_AUDIT.md
python scripts/audit_duplicates.py  # exact/near pair lists + sidecars
python scripts/build_splits.py      # splits.json + sidecar + targets.json + name map
pytest -q                          # data tests skip when data/raw is absent
```

With no `data/raw`, the data tests skip and the suite still passes; with data, all
manifest/split tests run (14 passed as of 1.4).

## 9. Limitations and open items

- Four cross-partition near pairs are pending human confirmation (§6).
- Identity counts range from 1 to 530; 5,591 of 5,749 identities have fewer than 10
  images, which is why the 20+ threshold leaves 62 identities.
- The same identity appears in several partitions by design; no identity-disjoint claim
  is made anywhere.
- Raw images stay local and are never committed; only code, configs and hashes are.