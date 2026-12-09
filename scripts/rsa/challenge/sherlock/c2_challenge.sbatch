#!/bin/bash
#SBATCH --job-name=c2_challenge
#SBATCH --partition=mcfrank,normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-1
# HANDOFF_challenge_scoring.md C1-C2: task 0 the entry (after its checks), task 1 the control.
# Same corpus, fix (B) and default settings as every fit in fits_clean; code af896c8 (fitting code identical to b3a5f09).
set -euo pipefail
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore::FutureWarning
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export XDG_CACHE_HOME=$L_SCRATCH_JOB/xdg
cd "$WD/repo_challenge"
DIRS=(data/rsa_open/challenge/submission data/rsa_open/challenge/control)
D=${DIRS[$SLURM_ARRAY_TASK_ID]}
echo "dir $D host $(hostname) partition $SLURM_JOB_PARTITION commit $(git rev-parse --short HEAD) start $(date -Is)"
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  F=data/rsa_open/challenge/submission/challenge_similar_crowd_noisy_speaker.py
  echo "49d205f05e6b93e6146c214d8fcac30ac63b151a42bad41000b4f660f8d61cf6  $F" | sha256sum -c -
  $PY scripts/rsa/challenge/check_submission.py "$F"
fi
$PY scripts/rsa/open_compute_checks/rsa_grid.py fit --corpus "$WD/corpus_drop2.json" --grid "$D" --index 0 --out "$WD/fits_clean"
echo "end $(date -Is)"
