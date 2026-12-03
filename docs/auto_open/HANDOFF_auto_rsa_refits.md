# Handoff: bring the scores home, and a clean refit of the grid study (2026-12-03)

For the Sherlock session. Written by Claude Opus 5.5; not reviewed by a person. No agents, no Prolific.

**Why.** The PI is writing up the two RSA campaigns and the grid study as one piece. The records now live in a public
repository, https://github.com/mcfrank/auto-rsa, exported from this one by `scripts/rsa/export_auto_rsa.py`. Two
things are missing from it, and both need Sherlock:

1. **The per-trial scores of the grid run and the cross refit.** They exist only in `$SCRATCH`, which is purged about
   90 days after the files were last changed (mid-February for the November fits). Without them, any new comparison
   means refitting everything. **Do R0 first, whatever happens to the rest.**
2. **A clean refit.** In the final grid run, 24 of 36 grid fits and 11 of 27 others are flagged as not converged. The
   diagnostic traced the flags it examined to one chain stuck on the rating link of `pilot1_exp2`'s second measure
   (`RSA_GRID_REPORT.md` §4). The write-up needs fits that converge, plus the four closed theories that timed out.

**Rules.**
- What comes back is aggregates plus per-trial scores, and per-trial scores only for data that may be shared.
- **Mayn & Demberg 2022 and 2023 have no licence:**
  - `export-scores` writes their scores only as per-unit sums;
  - never commit their trials, or a corpus that contains them;
  - check that `index.json.gz` lists them under `unit_sum_study`.
- **The live studies' trials are already shared** de-identified (`data/rsa_shared/`), so per-trial scores on them may
  come back.

Code: `auto-psych-open` at this handoff's commit or later. It adds four things to
`scripts/rsa/open_compute_checks/rsa_grid.py`:
- `export-scores` (only the theories that `--grid` / `--extra` list);
- per-fold posterior summaries in every fit's `<name>.json`;
- `--target-accept`;
- a corpus option, `drop_second`.

## R0. The per-trial scores (urgent)

**a. The grid run** (`$SCRATCH/auto-psych/refits_1115/grid_fits/`, with the corpus that run used):
```bash
python -m src.rsa_open.grid grid36                       # the 36-theory manifest (files byte-identical to the fitted)
python scripts/rsa/open_compute_checks/rsa_grid.py export-scores --corpus <the run's corpus.json> \
    --fits $SCRATCH/auto-psych/refits_1115/grid_fits --grid grid36 --extra data/rsa_open/grid/discovered \
    --out scores_all_studies
```
- Expect 63 theories: 36 grid and 27 seed and discovered. The four timed-out closed theories are listed as not
  fitted.
- Copy `scores_all_studies/` to `data/rsa_open/grid/all_studies/per_trial/`, with a short README: run, settings,
  format (as in `data/rsa_open/grid/literature/per_trial/README.md`).
- Also commit the `studies.yaml` that built the corpus, with its paths described rather than absolute. Do not commit
  the corpus itself (it contains the unlicensed trials).

**b. The cross refit** (`$SCRATCH/auto-psych/refits_1115/cross_out/`). It merged the two chains' corpora in memory;
write that corpus, then export:
```bash
python - <<'EOF'
import sys; from pathlib import Path
sys.path.insert(0, "scripts/rsa/open_compute_checks")
from cross_refit import merged_blocks
from src.rsa_open.loop.fitting import write_corpus
write_corpus(Path("cross_corpus.json"), merged_blocks(Path("<open chain exp3 corpus.json>"), Path("<fixed chain exp3 corpus.json>")))
EOF
python scripts/rsa/open_compute_checks/rsa_grid.py export-scores --corpus cross_corpus.json \
    --fits $SCRATCH/auto-psych/refits_1115/cross_out --out scores_cross
```
- `export-scores` raises if a fit's length does not match the corpus, which is the check that the merge is the one
  the fits used.
- Copy to `data/rsa_open/live_v2/cross_refit/per_trial/` with a README.

Commit and push R0 on its own, before starting R1.

## R1. Which fix makes the fits converge (a short test, with the rule fixed in advance)

**Three theories, all flagged in the final run:**
- `grid_d0_nosal_graded_nocost` (in the diagnostic);
- `competitor_confusion_speaker` (in the diagnostic);
- `grid_d1_shrsingleton_bool_nocost`, the second-best grid theory.

**Two fixes, each fitted to all 23 studies with grouped 5-fold CV (the run's settings otherwise):**
- **A, keep every measure:** the same corpus, with `--warmup 3000 --target-accept 0.95`.
- **B, drop the measure that sticks:** the corpus rebuilt with `drop_second: [pilot1_exp2]` in `studies.yaml`
  (pilot 1's experiment 2 keeps its choices and loses its second, rating measure; units and folds are unchanged),
  with the default settings.

```bash
python scripts/rsa/open_compute_checks/rsa_grid.py fit --corpus corpus.json --grid <dir> --index $i \
    --warmup 3000 --target-accept 0.95 --out r1_A
python scripts/rsa/open_compute_checks/rsa_grid.py fit --corpus corpus_drop2.json --grid <dir> --index $i --out r1_B
```

**The rule:**
- If every fold of all three converges under **A**, use A for R2: it keeps all the data.
- Otherwise, if every fold of all three converges under **B**, use B.
- Otherwise run nothing further: report each fold's problems from the fits' `.json` (they now record every
  parameter's R-hat and ESS per fold) and stop.

Report which parameters failed in any fold that did not converge, whichever fix it was.

## R2. The clean refit

Every theory, with the fix R1 chose. Each fit's `.json` now keeps every fold's posterior summary (mean, sd, 5% and
95% quantiles, R-hat, bulk ESS for every theory and link parameter).

| set | theories | resources |
|---|---|---|
| grid | the 36 of `python -m src.rsa_open.grid` | an array on `mcfrank`, 2 CPUs and 16 GB per task, 4 days |
| seed and discovered | the 27 scored in the final run | an array on `mcfrank`, 4 CPUs and 16 GB per task, 4 days |
| the four that timed out | `closed_c0e1_…`, `closed_c0e2_…`, `closed_c0e3_…`, `closed_c1e3_…` | `mcfrank`, 8 CPUs and 32 GB per task, 7 days (the partition's limit) |

Fit the seed and discovered theories from `data/rsa_open/grid/discovered/` (`--grid data/rsa_open/grid/discovered`);
their indices are their order in its manifest. A theory that still does not finish in 7 days is reported as not
fittable in that time, and that is a result.

## R3. Report, page, scores

```bash
python scripts/rsa/open_compute_checks/rsa_grid.py report --corpus <corpus> --grid grid36 --out fits_clean \
    --extra data/rsa_open/grid/discovered
python scripts/rsa/open_compute_checks/grid_viz.py --corpus <corpus> --grid grid36 --fits fits_clean \
    --extra data/rsa_open/grid/discovered --out grid_viz.html --note "<what was fixed, and how>"
python scripts/rsa/open_compute_checks/rsa_grid.py export-scores --corpus <corpus> --fits fits_clean \
    --grid grid36 --extra data/rsa_open/grid/discovered --out per_trial
```

**Bring back**, to a new folder `data/rsa_open/grid/all_studies_clean/`, so the flagged run stays for comparison:
- `grid_report.{md,json}`;
- `grid_viz.html`;
- every `<theory>.json` (with the posterior summaries);
- `per_trial/` with its README;
- a README naming the fix.

**Write `docs/auto_open/RSA_GRID_CLEAN_REPORT.md`, against `RSA_GRID_REPORT.md`:**
1. Convergence: how many fits converge now, and the problems of any that do not.
2. Whether any ranking or contrast changed: the best grid theory, the axes' contrasts, the order of the seed and
   discovered theories, each study's best theory.
3. The four closed theories that timed out before: their scores, or that they did not finish.
4. **If fix B was used:** what `pilot1_exp2` contributes with only its choices.
5. Time per theory.

The driver then re-exports to auto-rsa.
