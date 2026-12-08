# Per-trial scores: the clean refit

Written by Claude Opus 5.5; not reviewed by a person.

Out-of-fold log predictive density of every trial, from the clean refit (2026-12-04 to 12-08; fix B, see
`../README.md`; grouped 5-fold CV, 4 chains × 1,000 + 1,000, dense mass, target accept 0.9, seed 0; `fixed3` at seed 1, whose
refit converged). It covers:
- the 36 grid theories;
- 30 of the 31 seed and discovered theories (`closed_c1e3_…` is still fitting);
- the challenge entry and its control.

**Ten fits are flagged as not converged** (`docs/auto_open/RSA_GRID_CLEAN_REPORT.md` §2; the flag is in each
`../<theory>.json`).

- `index.json.gz`: each block's per-trial study and unit labels (`rsa_grid.py export-scores`).
- `<theory>.npz`: float32, one key per block, one score per trial in the corpus's order. Block `pilot1_exp2` is
  scored on its choices only.
- **Mayn & Demberg 2022 and 2023 have no licence**, so their trials are not here one by one. Key `E__unit_sums` holds
  their scores summed per unit (258 units, 47 or more trials each). `unit_sum_names` and `unit_sum_study` in the
  index name them. Key `E` leaves those trials out.
- `studies.yaml`: what the corpus was built from, with paths described rather than absolute. The corpus itself is not
  committed, because it contains the unlicensed trials.

Checked on export (`check_export.py`):
- the totals match the fits to 0.0001 nats;
- no unit label looks like a participant id;
- the 2022 and 2023 studies appear only as unit sums.
