# Per-trial scores: the cross refit

Written by Claude Opus 5.5; not reviewed by a person.

Out-of-fold log predictive density of every trial, from the Sherlock run of `docs/auto_open/HANDOFF_cross_refit.md`
(2026-11-15/16; grouped 5-fold CV, 4 chains × 1,000 + 1,000, dense mass, target accept 0.9, seed 0): 13 theories, each
fitted jointly to the literature and stage 1's six experiments. Exported 2026-12-03
(`docs/auto_open/HANDOFF_auto_rsa_refits.md`, R0).

`fixed3_sole_exclusion_shadowing_heuristic` is flagged as not converged in this run; a re-fit of it converged but kept
no scores, so these are the flagged fit's (`docs/auto_open/CROSS_REFIT_REPORT.md`).

- `index.json.gz`: each block's per-trial study and unit labels (`rsa_grid.py export-scores`).
- `<theory>.npz`: float32, one key per block (`E`, `open_exp1`-`open_exp3`, `fixed_exp1`-`fixed_exp3`), one score per
  trial in the corpus's order. Inside a block the study label is the experiment only (`exp1`), so tell the two chains
  apart by the block's name.
- **Mayn & Demberg 2022 and 2023 have no licence**: their scores are in `E__unit_sums`, summed per unit (258 units, 47
  or more trials each), and key `E` leaves those trials out.
- The corpus (the two chains' experiment-3 corpora, merged by `cross_refit.merged_blocks`) is not committed, because
  it contains the unlicensed trials.

Checked on export: the totals match the original fits to 0.0001 nats, and no unit label looks like a participant id.
