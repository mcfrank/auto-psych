#!/bin/bash
set -euo pipefail
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore XDG_CACHE_HOME=${L_SCRATCH_JOB:-/tmp}/xdg
cd "$WD/repo_challenge"
$PY "$WD/clean_analysis.py" "$WD" "$WD/repo_challenge/data/rsa_open/grid/all_studies"
sacct -n -X -P -j 54693074,54693075,54693076,54822090 -o JobID,State,Elapsed,Partition,NodeList > "$WD/clean_sacct.txt"
echo ANALYSIS_DONE
