# Sprint 1 — LFW audit, duplicates, split, targets (explain sheet)

**What was built.** `scripts/audit_lfw.py` downloads LFW funneled through scikit-learn
(243,346,528-byte archive; 250,937,116 bytes extracted) and audits the real source:
13,233 images / 5,749 identities, with the 20+/50+/100+ counts (62/3,023, 12/1,560,
5/1,140). `scripts/audit_duplicates.py` found 0 exact SHA-256 pairs and 14 near pairs at
phash Hamming ≤ 4. `src/forget_me/data/split.py` + `scripts/build_splits.py` build the
deterministic 62-identity / 3,023-image split (1,823 train / 299 val / 299 probe /
602 test) and the D2 targets: P25, P21, P24, P05, P58, pilot P25. Tests regenerate the
split and compare hashes, check isolation and public-ID-only targets.
`docs/DATA_PROTOCOL.md` and `docs/DEVIATIONS.md` record the rules and the two deliberate
changes (name-bearing files local; no import-time directory creation).

**Why.** The audit decides whether the frozen subset is real before any training; the split
must be byte-reproducible and free of cross-partition duplicates; and the five targets must
be selectable by a published rule rather than by hand. At Gate 1 the four cross-partition
pairs were confirmed as duplicates. The approved rule moves the non-train image into train
and swaps in one train image of the same identity that belongs to no flagged pair
(`np.random.default_rng(42)`, pairs in audit order), which preserves every per-identity
partition total. The split hash changed to `2659185d412d8868c239ea98246c35c8ecdcd72d9158b220ceac44d7becd3955`
and the same-partition test now enforces the rule.

**Three likely discussion questions**

1. *Why 62 identities instead of the 100+ preference?* Because the measured audit shows
   100+ leaves only 5 identities, which cannot support five targets plus a pilot; 20+
   leaves 62 identities and 3,023 images, enough for the protocol. The threshold is a
   measured decision, not a guess.
2. *Why did the split hash change after Gate 1, and are the totals still right?* The repair
   moves one image out of a partition and one in, per pair, so global and per-identity
   counts stay 1,823/299/299/602; only the membership changed, hence a new hash. The
   regeneration test rebuilds the split and must match it.
3. *What can a fresh clone reproduce on its own?* The code, configs, hashes and the public-ID
   target list. The split itself and the duplicate pair list contain names and stay local,
   so regeneration needs the local data and report — a deliberate privacy trade-off, not
   an oversight.