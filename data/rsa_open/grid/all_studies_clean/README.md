# RSA grid on every study: the clean refit (2026-12-09)

Written by Claude Opus 5.5 from the Sherlock run of `docs/auto_open/HANDOFF_auto_rsa_refits.md` (R2-R3) and
`HANDOFF_challenge_scoring.md` (C2-C3); not reviewed by a person. Exploratory. The write-ups are
`docs/auto_open/RSA_GRID_CLEAN_REPORT.md` and `docs/auto_open/CHALLENGE_SCORING_REPORT.md`. November's flagged run
stays in `../all_studies/` for comparison.

**The fix (fix B).** Every theory refit on November's corpus with open pilot 1 experiment 2's second (probed rating)
measure dropped and its choices kept (`drop_second: [pilot1_exp2]`). Default sampler settings: grouped 5-fold CV,
4 chains × 1,000 + 1,000, dense mass, target accept 0.9, seed 0. The PI chose B on 2026-12-04 before the pre-set
comparison with fix A had finished; A then failed its third test, so the rule would also have chosen B.

- **What is here:**
  - the 36 grid theories;
  - the 31 seed and discovered theories;
  - the challenge entry and its control.
- **Second seed:** `fixed3` is here at sampler seed 1, whose refit converged (the rule fixed before any result:
  `docs/auto_open/CHALLENGE_SCORING_REPORT.md`, above C1); every other theory at seed 0. `second_seed/` holds the
  seed-1 records of `closed_c0e3`, `cons_d2` and `fixed3`, `fixed3`'s seed-0 record, and `compare_seeds.json`.
- **Convergence:** 56 of 67 converge, plus both challenge fits. The eleven that do not are listed in the report (§2) and
  flagged in their json.
- **Files:**
  - `grid_report.{md,json}`: each theory against plain RSA (`grid_d1_nosal_bool_nocost`), pooled and per study with
    clustered SEs, and the axis contrasts. The depth-0 pairs are included in its contrasts; the report's table
    excludes them, as November's did.
  - `grid_viz.html`: the page.
  - One `<theory>.json` per fit: converged flag, seconds, settings, and every fold's problems and posterior summaries.
  - `per_trial/`: out-of-fold scores per trial (README there).
  - `challenge/`: the entry's pairwise differences and the held-out test (README there).
  - `counted_analysis.json`: `clean_analysis.py` on the fits as reported (pooled and per-study ELPD, the entry's
    differences, convergence), the numbers behind both reports and `write_pairwise.py`; `se_new.json`: the entry
    against `closed_c0e1` and `closed_c0e2` (C3).
- **The fit files and corpus** (each theory's `.npz` of out-of-fold trial scores, every `.json`, and
  `corpus_drop2.json`) are in the private Redivis dataset `mcfrank.rsa_open_clean_refit_fits:8xhn` (v1.0), listed
  with md5s in `redivis_manifest.csv`. They hold trial-level data of the unlicensed studies: keep the dataset private.
