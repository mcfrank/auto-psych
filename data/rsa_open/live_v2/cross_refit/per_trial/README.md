# Per-trial scores: the cross refit

Written by Claude Opus 5.5; not reviewed by a person.

Out-of-fold log predictive density of every trial, from the Sherlock run of `docs/auto_open/HANDOFF_cross_refit.md`
(2026-11-15/16; grouped 5-fold CV, 4 chains × 1,000 + 1,000, dense mass, target accept 0.9, seed 0): 13 theories, each
fitted jointly to the literature and stage 1's six experiments. Exported 2026-12-03
(`docs/auto_open/HANDOFF_auto_rsa_refits.md`, R0). Re-exported 2026-12-10 (`docs/auto_open/HANDOFF_md_licence.md`, step 2), when Mayn & Demberg 2022 and 2023 were licensed
CC BY 4.0: their trials are now scored one by one, like every other study's.

`fixed3_sole_exclusion_shadowing_heuristic` is flagged as not converged in this run; a re-fit of it converged but kept
no scores, so these are the flagged fit's (`docs/auto_open/CROSS_REFIT_REPORT.md`).

- `index.json.gz`: each block's per-trial study and unit labels (`rsa_grid.py export-scores`).
- `<theory>.npz`: float32, one key per block (`E`, `open_exp1`-`open_exp3`, `fixed_exp1`-`fixed_exp3`), one score per
  trial in the corpus's order. Inside a block the study label is the experiment only (`exp1`), so tell the two chains
  apart by the block's name.
- Every trial of every study is scored one by one, Mayn & Demberg 2022 and 2023 included; the index's
  `restricted_studies` is empty and no block has `__unit_sums`. (The export of 2026-12-03 held those two studies as
  per-unit sums, because they had no licence then.)
- The corpus (the two chains' experiment-3 corpora, merged by `cross_refit.merged_blocks`) is not committed; the
  merge is in `scripts/rsa/challenge/sherlock/r0.sbatch`.

Checked on export: the totals match the original fits to 0.0001 nats, and no unit label looks like a participant id.
Checked on the re-export: no study is held as unit sums; on the studies the earlier export had per trial the scores
are identical to it, and the 2022 and 2023 scores sum per unit to its unit sums (largest difference 7.6e-06 nats).
