# Sherlock scripts behind the challenge scoring and the clean refit's analysis

Written by Claude Opus 5.5; not reviewed by a person. These ran on Sherlock in `$SCRATCH/auto-psych/refits_1203/`
(`docs/auto_open/HANDOFF_challenge_scoring.md`, `CHALLENGE_SCORING_REPORT.md`, `RSA_GRID_CLEAN_REPORT.md`). They are
kept as the record of what produced the committed numbers, not as tools for this checkout: paths are Sherlock's, and
the held-out corpus (`corpus_heldout.json`) is not in this repository. The clean refit's corpus is, since
2026-12-10, when Mayn & Demberg 2022 and 2023 were licensed CC BY 4.0: `data/rsa_open/grid/corpus/corpus_drop2.json`.
`$SCRATCH/auto-psych/refits_1203/` itself was deleted on 2026-12-09, after its files were checked to be committed,
archived on Redivis, superseded, or rebuilt by committed code.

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
| `r0.sbatch` | R0: regenerates the 36 grid theories (`python -m src.rsa_open.grid`, checked identical to November's) and exports November's per-trial scores | `grid36/`, `scores_all_studies/`, `scores_cross/` (Sherlock) |
| `r1_corpus.sbatch`, `studies_drop2.yaml` | R1: fix B's corpus, November's studies with `pilot1_exp2`'s second measure dropped (its inputs are in `refits_1115/data/` on Sherlock) | `corpus_drop2.json` (`data/rsa_open/grid/corpus/`) |
| `r1_array.sbatch` | R1: the fix A / fix B test fits on three theories | `r1_A/`, `r1_B/` (Sherlock) |
| `r2_grid.sbatch`, `r2_disc.sbatch`, `r2_slow.sbatch` | R2: the clean refit of the 36 grid theories, the discovered theories, and the slow closed ones (owner node, 7 days) | `fits_clean/` |
| `c2_challenge.sbatch` | C2: the challenge entry and its control, fitted like the others | `fits_clean/` |
| `r3_run.sh` | R3 on `fits_clean/` (before the second seed): report, page, per-trial export | superseded by `r3_counted.sh` |
| `check_export.py` | the export check: per-trial totals equal the fits', the studies the export names as restricted only as per-unit sums (none since 2026-12-10), no unit label that looks like a participant id | printed (`ALL OK`) |
| `heldout_units.sh` | C4: the held-out comparison's design units | `heldout/pilot1_exp3_units.json` (Sherlock) |
| `prelim_compare.py` | the preliminary entry comparison on the fits finished by 2026-12-05 | superseded |
| `seedtest.sh` | the test run of `rsa_grid.py fit --seed` before c6e15cd | printed |
| `r3_counted.sh` | the second-seed rule applied (`fits_counted/` = `fits_clean/` with each converged seed-1 fit swapped in: `fixed3`), then the report, page, per-trial export, export check and `clean_analysis.py` on it | `data/rsa_open/grid/all_studies_clean/` (report, page, `per_trial/`), `counted_analysis.json` → `write_pairwise.py` |

**The fits themselves** (`fits_counted/`, i.e. the 69 as reported, the second-seed record, and `corpus_drop2.json`,
the corpus whose block and trial order the `.npz` arrays follow) are archived in the Redivis dataset
`mcfrank.rsa_open_clean_refit_fits:8xhn` (v1.0, released 2026-12-09; tables `fits`, `second_seed`, `corpus`;
`scripts/rsa/challenge/redivis_fits_archive.py`; file list with md5s, all verified on Redivis:
`data/rsa_open/grid/all_studies_clean/redivis_manifest.csv`). It was private until 2026-12-10, when the PI made it
public (`open`, after the 2022 and 2023 studies were licensed CC BY 4.0): anyone can view, query and download it.

Every file of the transfer's output folder (`heldout/`) is committed under
`data/rsa_open/grid/all_studies_clean/challenge/` (checked by md5 before the scratch directory was deleted).
