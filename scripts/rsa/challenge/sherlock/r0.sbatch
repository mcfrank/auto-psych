#!/bin/bash
#SBATCH --job-name=r0_export
#SBATCH --partition=mcfrank,normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=15600M
#SBATCH --time=03:00:00
# HANDOFF_auto_rsa_refits.md R0: the November runs' per-trial scores in portable form. Reads the originals only.
set -euo pipefail
OLD=$SCRATCH/auto-psych/refits_1115
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export XDG_CACHE_HOME=$L_SCRATCH_JOB/xdg
cd "$WD/repo"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD)"
G=scripts/rsa/open_compute_checks/rsa_grid.py

$PY -m src.rsa_open.grid "$WD/grid36"
for f in "$WD"/grid36/*.py; do cmp -s "$f" "$OLD/grid/$(basename "$f")" || { echo "DIFFERS from the fitted file: $f"; exit 1; }; done
echo "grid36: $(ls "$WD"/grid36/*.py | wc -l) files, identical to the fitted ones"
$PY $G export-scores --corpus "$OLD/grid_corpus.json" --fits "$OLD/grid_fits" --grid "$WD/grid36" \
    --extra data/rsa_open/grid/discovered --out "$WD/scores_all_studies"
$PY "$WD/check_export.py" "$OLD/grid_corpus.json" "$OLD/grid_fits" "$WD/scores_all_studies" 63

$PY - "$OLD" "$WD" <<'EOF'
import sys; from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts/rsa/open_compute_checks")
from cross_refit import merged_blocks
from src.rsa_open.loop.fitting import write_corpus
old, wd = Path(sys.argv[1]), Path(sys.argv[2])
write_corpus(wd / "cross_corpus.json", merged_blocks(old / "data/open_exp3_corpus.json", old / "data/fixed_exp3_corpus.json"))
EOF
$PY $G export-scores --corpus "$WD/cross_corpus.json" --fits "$OLD/cross_out" --out "$WD/scores_cross"
$PY "$WD/check_export.py" "$WD/cross_corpus.json" "$OLD/cross_out" "$WD/scores_cross" 13
du -sh "$WD/scores_all_studies" "$WD/scores_cross"
echo "end $(date -Is)"
