#!/bin/bash
#SBATCH --job-name=r1
#SBATCH --partition=mcfrank
#SBATCH --cpus-per-task=2
#SBATCH --mem=15600M
#SBATCH --time=4-00:00:00
#SBATCH --array=0-5
# R1: tasks 0-2 fix A (more warmup, higher target accept, all measures); 3-5 fix B (second measure dropped, defaults).
set -euo pipefail
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore::FutureWarning
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export XDG_CACHE_HOME=$L_SCRATCH_JOB/xdg
cd "$WD/repo"
DISC=data/rsa_open/grid/discovered
DIRS=("$WD/grid36" "$DISC" "$WD/grid36")
NAMES=(grid_d0_nosal_graded_nocost competitor_confusion_speaker grid_d1_shrsingleton_bool_nocost)
i=$((SLURM_ARRAY_TASK_ID % 3)); D=${DIRS[$i]}; NAME=${NAMES[$i]}
IDX=$($PY -c "import sys,yaml; n=[e['name'] for e in yaml.safe_load(open(sys.argv[1]+'/models_manifest.yaml'))['models']]; print(n.index(sys.argv[2]))" "$D" "$NAME")
if [ "$SLURM_ARRAY_TASK_ID" -lt 3 ]; then
  FIX=A; ARGS=(--corpus "$WD/corpus.json" --warmup 3000 --target-accept 0.95)
else
  FIX=B; ARGS=(--corpus "$WD/corpus_drop2.json")
fi
echo "fix $FIX $NAME index $IDX host $(hostname) commit $(git rev-parse --short HEAD) start $(date -Is)"
$PY scripts/rsa/open_compute_checks/rsa_grid.py fit "${ARGS[@]}" --grid "$D" --index "$IDX" --out "$WD/r1_$FIX"
echo "end $(date -Is)"
