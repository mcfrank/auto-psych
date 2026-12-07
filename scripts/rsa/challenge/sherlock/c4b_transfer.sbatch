#!/bin/bash
#SBATCH --job-name=c4b_transfer
#SBATCH --partition=mcfrank,owners,normal
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=15600M
#SBATCH --time=08:00:00
#SBATCH --array=0
# C4.2 addendum (2026-12-06): the clean table's best other theory, closed_c0e3. each theory fitted (MAP) to every other block, scored on pilot1_exp3 (link only fitted there, 4 of 5 folds).
set -euo pipefail
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore::FutureWarning
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export XDG_CACHE_HOME=$L_SCRATCH_JOB/xdg
cd "$WD/repo_challenge"
DI=data/rsa_open/grid/discovered
T=($DI/closed_c0e3_boundary_avoidable_ambiguity_listener.py)
F=${T[$SLURM_ARRAY_TASK_ID]}
echo "theory $F sha $(sha256sum "$F" | cut -c1-16) host $(hostname) commit $(git rev-parse --short HEAD) start $(date -Is)"
$PY scripts/rsa/challenge/transfer.py "$WD/corpus_heldout.json" "$F" --out "$WD/heldout" --only pilot1_exp3 --assign-folds
echo "end $(date -Is)"
$PY "$WD/heldout_compare.py" "$WD/corpus_heldout.json" "$WD/heldout"
