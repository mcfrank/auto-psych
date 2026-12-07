#!/bin/bash
#SBATCH --job-name=c4_build
#SBATCH --partition=mcfrank,owners,normal
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=15600M
#SBATCH --time=01:00:00
# C4.1: the held-out corpus (fix B's corpus + pilot1_exp3).
set -euo pipefail
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore XDG_CACHE_HOME=$L_SCRATCH_JOB/xdg
cd "$WD/repo_challenge"
P=$SCRATCH/auto-psych/rsa_open_live/cells/open_chain_0/outputs/experiment3/design/frozen/paradigm.json
echo "start $(date -Is) commit $(git rev-parse --short HEAD) paradigm sha $(sha256sum "$P" | cut -c1-16)"
rm -f "$WD/corpus_heldout.json"
$PY "$WD/heldout_build.py" "$WD/corpus_drop2.json" "$P" "$WD/corpus_heldout.json"
echo "end $(date -Is)"
