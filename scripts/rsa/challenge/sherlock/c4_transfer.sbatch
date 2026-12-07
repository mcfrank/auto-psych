#!/bin/bash
#SBATCH --job-name=c4_transfer
#SBATCH --partition=mcfrank,owners,normal
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=15600M
#SBATCH --time=08:00:00
#SBATCH --array=0-7
# C4.2: each theory fitted (MAP) to every other block, scored on pilot1_exp3 (link only fitted there, 4 of 5 folds).
set -euo pipefail
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore::FutureWarning
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export XDG_CACHE_HOME=$L_SCRATCH_JOB/xdg
cd "$WD/repo_challenge"
DI=data/rsa_open/grid/discovered
T=(data/rsa_open/challenge/submission/challenge_similar_crowd_noisy_speaker.py
   data/rsa_open/challenge/control/challenge_control_c1e2_own_speaker.py
   $DI/closed_c1e2_contrastive_extremity_noisy_speaker.py
   $DI/cons_d2_dup_rich_emp_sur_red_asp_int_avo_comp_conf_bind_att.py
   $DI/fixed2_contrastive_anchor_decision_l2.py
   $DI/fixed3_sole_exclusion_shadowing_heuristic.py
   "$WD/grid36/grid_d1_nosal_bool_nocost.py"
   "$WD/grid36/grid_d1_lstsingleton_bool_nocost.py")
F=${T[$SLURM_ARRAY_TASK_ID]}
echo "theory $F sha $(sha256sum "$F" | cut -c1-16) host $(hostname) commit $(git rev-parse --short HEAD) start $(date -Is)"
$PY scripts/rsa/challenge/transfer.py "$WD/corpus_heldout.json" "$F" --out "$WD/heldout" --only pilot1_exp3 --assign-folds
echo "end $(date -Is)"
