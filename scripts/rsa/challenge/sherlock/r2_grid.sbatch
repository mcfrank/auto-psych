#!/bin/bash
#SBATCH --job-name=r2_grid
#SBATCH --partition=mcfrank
#SBATCH --cpus-per-task=2
#SBATCH --mem=15600M
#SBATCH --time=4-00:00:00
#SBATCH --array=0-35
# R2, the clean refit. usage: sbatch r2_grid.sbatch A|B  (the fix R1's rule picked)
set -euo pipefail
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore::FutureWarning
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export XDG_CACHE_HOME=$L_SCRATCH_JOB/xdg
cd "$WD/repo"
case "$1" in
  A) ARGS=(--corpus "$WD/corpus.json" --warmup 3000 --target-accept 0.95);;
  B) ARGS=(--corpus "$WD/corpus_drop2.json");;
  *) echo "fix must be A or B"; exit 1;;
esac
echo "fix $1 index $SLURM_ARRAY_TASK_ID host $(hostname) commit $(git rev-parse --short HEAD) start $(date -Is)"
$PY scripts/rsa/open_compute_checks/rsa_grid.py fit "${ARGS[@]}" --grid "$WD/grid36" --index "$SLURM_ARRAY_TASK_ID" --out "$WD/fits_clean"
echo "end $(date -Is)"
