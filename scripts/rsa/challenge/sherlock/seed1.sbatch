#!/bin/bash
#SBATCH --job-name=seed1
#SBATCH --partition=mcfrank
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=7-00:00:00
# Second-seed refit (sampler seed 1, same folds, fix B corpus, default settings) of the flagged theories.
# usage: sbatch --array=<indices into data/rsa_open/grid/discovered> seed1.sbatch
set -euo pipefail
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore::FutureWarning
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export XDG_CACHE_HOME=$L_SCRATCH_JOB/xdg
cd "$WD/repo_seed1"
echo "seed 1 index $SLURM_ARRAY_TASK_ID host $(hostname) commit $(git rev-parse --short HEAD) start $(date -Is)"
$PY scripts/rsa/open_compute_checks/rsa_grid.py fit --corpus "$WD/corpus_drop2.json" --grid data/rsa_open/grid/discovered \
    --index "$SLURM_ARRAY_TASK_ID" --out "$WD/fits_seed1" --seed 1
echo "end $(date -Is)"
