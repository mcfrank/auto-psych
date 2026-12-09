#!/bin/bash
# Run the grid tests in the scratch clone. usage: sbatch seedtest.sh <pytest -k expr or empty>
set -uo pipefail
cd "$SCRATCH/auto-psych/refits_1203/repo_seedtest"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 XDG_CACHE_HOME=${L_SCRATCH_JOB:-/tmp}/xdg
PYTHONPATH=$SCRATCH/pytest_pkgs $SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rsa_open_grid.py ${1:+-k "$1"}
echo "PYTEST_EXIT $?"
