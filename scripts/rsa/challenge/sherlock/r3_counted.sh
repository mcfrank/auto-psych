#!/bin/bash
# The second-seed rule applied (CHALLENGE_SCORING_REPORT.md, above C1): fits_counted = fits_clean with each theory
# whose seed-1 fit converged replaced by it (only fixed3). Then R3 (report, page, per-trial scores) and the analysis
# on it, into counted/. fits_clean stays as the seed-0 record.
set -euo pipefail
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore XDG_CACHE_HOME=${L_SCRATCH_JOB:-/tmp}/xdg
F=$WD/fits_counted; O=$WD/counted
rm -rf "$F" "$O"; mkdir -p "$F" "$O"
for f in "$WD"/fits_clean/*.npz; do n=$(basename "$f" .npz); cp "$WD/fits_clean/$n.npz" "$WD/fits_clean/$n.json" "$F/"; done
SWAPPED=()
for j in "$WD"/fits_seed1/*.json; do
  n=$(basename "$j" .json)
  if "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$j'))['converged'] else 1)"; then
    cp "$WD/fits_seed1/$n.npz" "$WD/fits_seed1/$n.json" "$F/"; SWAPPED+=("$n")
  fi
done
echo "seed-1 fits that count: ${SWAPPED[@]+"${SWAPPED[@]}"}"
cd "$WD/repo_challenge"
EXTRA=(--extra data/rsa_open/grid/discovered --extra data/rsa_open/challenge/submission --extra data/rsa_open/challenge/control)
NOTE="Clean refit (December 2026): every theory refit on the same corpus with open pilot 1 experiment 2's second (rating) measure dropped (fix B; its choices kept), default sampler settings, 5 folds, sampler seed 0; fixed3 at seed 1, whose refit converged (the second-seed rule). Grid and discovered theories, the challenge entry and its control."
$PY scripts/rsa/open_compute_checks/rsa_grid.py report --corpus "$WD/corpus_drop2.json" --grid "$WD/grid36" --out "$F" "${EXTRA[@]}"
$PY scripts/rsa/open_compute_checks/grid_viz.py --corpus "$WD/corpus_drop2.json" --grid "$WD/grid36" --fits "$F" "${EXTRA[@]}" --out "$O/grid_viz.html" --note "$NOTE"
$PY scripts/rsa/open_compute_checks/rsa_grid.py export-scores --corpus "$WD/corpus_drop2.json" --fits "$F" --grid "$WD/grid36" "${EXTRA[@]}" --out "$O/per_trial"
$PY "$WD/check_export.py" "$WD/corpus_drop2.json" "$F" "$O/per_trial" "$(ls "$F"/*.npz | wc -l)"
$PY "$WD/clean_analysis.py" "$WD" "$WD/repo_challenge/data/rsa_open/grid/all_studies" fits_counted counted_analysis.json
echo COUNTED_DONE
