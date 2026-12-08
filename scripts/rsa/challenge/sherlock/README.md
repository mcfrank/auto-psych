# Sherlock scripts behind the challenge scoring and the clean refit's analysis

Written by Claude Opus 5.5; not reviewed by a person. These ran on Sherlock in `$SCRATCH/auto-psych/refits_1203/`
(`docs/auto_open/HANDOFF_challenge_scoring.md`, `CHALLENGE_SCORING_REPORT.md`, `RSA_GRID_CLEAN_REPORT.md`). They are
kept as the record of what produced the committed numbers, not as tools for this checkout: paths are Sherlock's, and
the clean refit's corpus (`corpus_drop2.json`) and the held-out corpus (`corpus_heldout.json`) hold Mayn & Demberg
2022 and 2023 trials, which have no licence, so they are not in this repository.

| script | what | output (committed copy) |
|---|---|---|
| `clean_analysis.py`, `clean_analysis.sh` | (optionally on another fits folder) convergence per fold, pooled and per-study scores, the entry's differences with unit-clustered SEs, complexity | `clean_analysis.json` (Sherlock) → `write_pairwise.py` |
| `write_pairwise.py` | the entry's pairwise differences from `clean_analysis.json` | `data/rsa_open/grid/all_studies_clean/challenge/pairwise_differences.json` |
| `se_new.py`, `se_new.sh` | the entry against `closed_c0e1` and `closed_c0e2`, which finished last | `se_new.json` (numbers in `CHALLENGE_SCORING_REPORT.md` C3) |
| `heldout_build.py`, `c4_build.sbatch` | C4.1: the clean refit's corpus plus open pilot 1 experiment 3 as `pilot1_exp3`, from the shared trials | `corpus_heldout.json` (Sherlock only) |
| `c4_transfer.sbatch`, `c4b_transfer.sbatch` | C4.2: `scripts/rsa/challenge/transfer.py` per theory (MAP), scored on `pilot1_exp3` | `heldout/*.transfer.npz` (Sherlock only) |
| `heldout_compare.py` | C4.3: each theory's total on `pilot1_exp3`, the entry's difference, SE clustered on the 30 design units | `data/rsa_open/grid/all_studies_clean/challenge/heldout_compare.json` |
| `heldout_diag.py` | aggregates of the slider answers against a literal listener (C4 "the data are sound") | printed only |
| `seed1.sbatch` | the second-seed refits (sampler seed 1, same folds) of the flagged `closed_c0e3`, `cons_d2`, `fixed3` | `fits_seed1/` (Sherlock) |
| `compare_seeds.py`, `compare_seeds.sh` | seed 0 against seed 1 for each refit theory: per-study scores, the entry's margins | `data/rsa_open/grid/all_studies_clean/second_seed/compare_seeds.json` |
| `r3_counted.sh` | the second-seed rule applied (`fits_counted/` = `fits_clean/` with each converged seed-1 fit swapped in: `fixed3`), then the report, page, per-trial export, export check and `clean_analysis.py` on it | `data/rsa_open/grid/all_studies_clean/` (report, page, `per_trial/`), `counted_analysis.json` → `write_pairwise.py` |

The transfer `.npz` files are not committed: each holds every block's scores, including the unlicensed studies'
trials.
