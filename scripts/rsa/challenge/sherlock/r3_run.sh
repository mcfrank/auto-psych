#!/bin/bash
# R3 + C3: report, page, per-trial scores over fits_clean (fix B corpus). Rerun when the last closed fits finish.
set -euo pipefail
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore XDG_CACHE_HOME=${L_SCRATCH_JOB:-/tmp}/xdg
cd "$WD/repo_challenge"
EXTRA=(--extra data/rsa_open/grid/discovered --extra data/rsa_open/challenge/submission --extra data/rsa_open/challenge/control)
NOTE="Clean refit (December 2026): every theory refit on the same corpus with open pilot 1 experiment 2's second (rating) measure dropped (fix B; its choices kept), default sampler settings, 5 folds. Grid and discovered theories, the challenge entry and its control."
$PY scripts/rsa/open_compute_checks/rsa_grid.py report --corpus "$WD/corpus_drop2.json" --grid "$WD/grid36" --out "$WD/fits_clean" "${EXTRA[@]}"
$PY scripts/rsa/open_compute_checks/grid_viz.py --corpus "$WD/corpus_drop2.json" --grid "$WD/grid36" --fits "$WD/fits_clean" "${EXTRA[@]}" --out "$WD/grid_viz.html" --note "$NOTE"
rm -rf "$WD/per_trial"
$PY scripts/rsa/open_compute_checks/rsa_grid.py export-scores --corpus "$WD/corpus_drop2.json" --fits "$WD/fits_clean" --grid "$WD/grid36" "${EXTRA[@]}" --out "$WD/per_trial"
N=$(ls "$WD"/fits_clean/*.npz | wc -l)
$PY "$WD/check_export.py" "$WD/corpus_drop2.json" "$WD/fits_clean" "$WD/per_trial" "$N"
echo R3_DONE
