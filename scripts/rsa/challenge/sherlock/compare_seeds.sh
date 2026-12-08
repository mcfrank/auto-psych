#!/bin/bash
set -euo pipefail
WD=$SCRATCH/auto-psych/refits_1203
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore XDG_CACHE_HOME=${L_SCRATCH_JOB:-/tmp}/xdg
cd "$WD/repo_challenge"
$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python "$WD/compare_seeds.py" "$WD"
