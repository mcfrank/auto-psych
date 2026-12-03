# Per-trial scores: the grid and the seed and discovered theories on every study

Written by Claude Opus 5.5; not reviewed by a person.

Out-of-fold log predictive density of every trial, from the Sherlock run of `docs/auto_open/RSA_GRID.md` (2026-11-15 to
11-17; grouped 5-fold CV, 4 chains × 1,000 + 1,000, dense mass, target accept 0.9, seed 0): the 36 grid theories and
27 of the 31 seed and discovered theories. The other four timed out at 48 hours (`closed_c0e1_…`, `closed_c0e2_…`,
`closed_c0e3_…`, `closed_c1e3_…`). Exported 2026-12-03 (`docs/auto_open/HANDOFF_auto_rsa_refits.md`, R0).

**24 of the 36 grid fits and 11 of the 27 others are flagged as not converged** (`docs/auto_open/RSA_GRID_REPORT.md`
§4; the flag is in each `../<theory>.json`).

- `index.json.gz`: each block's per-trial study and unit labels (`rsa_grid.py export-scores`).
- `<theory>.npz`: float32, one key per block, one score per trial in the corpus's order.
- **Mayn & Demberg 2022 and 2023 have no licence**, so their trials are not here one by one. Key `E__unit_sums` holds
  their scores summed per unit (258 units, 47 or more trials each); `unit_sum_names` and `unit_sum_study` in the index
  name them. Key `E` leaves those trials out.
- `studies.yaml`: what the corpus was built from, with paths described rather than absolute. The corpus itself is not
  committed, because it contains the unlicensed trials.

Checked on export: the totals match the original fits to 0.0001 nats, and no unit label looks like a participant id.
