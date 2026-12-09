# The challenge entry's scores against the clean refit

Written by Claude Opus 5.5; not reviewed by a person. The write-up is `docs/auto_open/CHALLENGE_SCORING_REPORT.md`;
the scripts that produced these files are in `scripts/rsa/challenge/sherlock/` (README there).

- `pairwise_differences.json`: the entry minus each comparison theory (its control, `closed_c1e2`, `closed_c0e3`,
  the best grid theory, `cons_d2`, `fixed2`, `fixed3`, plain RSA), summed out-of-fold log predictive density on the
  clean refit, with unit-clustered SEs: pooled, without production, on the choice-only blocks, and per study. Each
  theory's convergence flag is included. Study sums only; Mayn & Demberg 2022 and 2023 appear only as study totals.
  Seed 0, except `fixed3`, which counts at seed 1 because its second-seed fit converged (the rule is in the report,
  above C1; the file's `seed` field gives each theory's).
- `heldout_compare.json`: C4, the held-out test on open pilot 1 experiment 3 (`pilot1_exp3`): each theory's total,
  the entry's difference, the SE clustered on the 30 design units, and the units on which the entry is ahead.
- `heldout_scores/`: C4's inputs, enough to recompute `heldout_compare.json` (`heldout_compare.py`):
  `<theory>.transfer.npz` (one key, `pilot1_exp3`: the score of each of its 4,650 trials, in the corpus's order),
  `<theory>.transfer.json` (the theory's MAP parameters fitted without the block, and the total), and
  `pilot1_exp3_units.json` (each trial's design unit). The block was built from `data/rsa_shared/` (de-identified).
