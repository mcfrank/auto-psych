# Per-trial scores: the grid and the seed and discovered theories on every study

Written by Claude Opus 5.5; not reviewed by a person.

Out-of-fold log predictive density of every trial, from the Sherlock run of `docs/auto_open/RSA_GRID.md` (2026-11-15 to
11-17; grouped 5-fold CV, 4 chains × 1,000 + 1,000, dense mass, target accept 0.9, seed 0): the 36 grid theories and
27 of the 31 seed and discovered theories. The other four timed out at 48 hours (`closed_c0e1_…`, `closed_c0e2_…`,
`closed_c0e3_…`, `closed_c1e3_…`). Exported 2026-12-03 (`docs/auto_open/HANDOFF_auto_rsa_refits.md`, R0). Re-exported 2026-12-10 (`docs/auto_open/HANDOFF_md_licence.md`, step 2), when Mayn & Demberg 2022 and 2023 were licensed
CC BY 4.0: their trials are now scored one by one, like every other study's.

**24 of the 36 grid fits and 11 of the 27 others are flagged as not converged** (`docs/auto_open/RSA_GRID_REPORT.md`
§4; the flag is in each `../<theory>.json`).

- `index.json.gz`: each block's per-trial study and unit labels (`rsa_grid.py export-scores`).
- `<theory>.npz`: float32, one key per block, one score per trial in the corpus's order.
- Every trial of every study is scored one by one, Mayn & Demberg 2022 and 2023 included; the index's
  `restricted_studies` is empty and no block has `__unit_sums`. (The export of 2026-12-03 held those two studies as
  per-unit sums, because they had no licence then.)
- `studies.yaml`: what the corpus was built from, with paths described rather than absolute. This corpus is not
  committed; it differs from the committed `../../corpus/corpus_drop2.json` only in `pilot1_exp2`'s second measure
  (kept here), so the arrays follow that file's block and trial order.

Checked on export: the totals match the original fits to 0.0001 nats, and no unit label looks like a participant id.
Checked on the re-export: no study is held as unit sums; on the studies the earlier export had per trial the scores
are identical to it, and the 2022 and 2023 scores sum per unit to its unit sums (largest difference 7.6e-06 nats).
