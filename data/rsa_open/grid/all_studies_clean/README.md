# RSA grid on every study: the clean refit (2026-12-06, provisional)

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
  - 28 of the 31 seed and discovered theories (`closed_c0e1`, `closed_c0e2` and `closed_c1e3` are still fitting);
  - the challenge entry and its control.
- **Convergence:** 55 of 64 converge, plus both challenge fits. The nine that do not are listed in the report (§2) and
  flagged in their json.
- **Files:**
  - `grid_report.{md,json}`: each theory against plain RSA (`grid_d1_nosal_bool_nocost`), pooled and per study with
    clustered SEs, and the axis contrasts. The depth-0 pairs are included in its contrasts; the report's table
    excludes them, as November's did.
  - `grid_viz.html`: the page.
  - One `<theory>.json` per fit: converged flag, seconds, settings, and every fold's problems and posterior summaries.
  - `per_trial/`: out-of-fold scores per trial (README there).
