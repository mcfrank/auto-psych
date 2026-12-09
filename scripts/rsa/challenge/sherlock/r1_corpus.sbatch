#!/bin/bash
#SBATCH --job-name=r1_corpus
#SBATCH --partition=mcfrank,normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=15600M
#SBATCH --time=01:00:00
# R1 fix B's corpus: the November studies with pilot1_exp2's second measure dropped; checked to differ in nothing else.
set -euo pipefail
OLD=$SCRATCH/auto-psych/refits_1115
WD=$SCRATCH/auto-psych/refits_1203
PY=$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
export XDG_CACHE_HOME=$L_SCRATCH_JOB/xdg
cd "$WD/repo"
echo "start $(date -Is) commit $(git rev-parse --short HEAD)"
cp "$OLD/grid_corpus.json" "$WD/corpus.json"
cp "$OLD/studies.yaml" "$WD/studies_drop2.yaml"
printf '\ndrop_second: [pilot1_exp2]\n' >> "$WD/studies_drop2.yaml"
$PY scripts/rsa/open_compute_checks/rsa_grid.py corpus --studies "$WD/studies_drop2.yaml" --out "$WD/corpus_drop2.json"
$PY - "$WD" <<'EOF'
import sys; from pathlib import Path
sys.path.insert(0, ".")
import numpy as np
from src.rsa_open.corpus import assign_folds
from src.rsa_open.loop.fitting import read_corpus
wd = Path(sys.argv[1])
a, b = read_corpus(wd / "corpus.json"), read_corpus(wd / "corpus_drop2.json")
assert [x.name for x in a] == [x.name for x in b]
for x, y in zip(a, b):
    assert x.units == y.units and x.sources == y.sources and x.fixed == y.fixed, x.name
    assert np.array_equal(assign_folds(x, 5, seed=0), assign_folds(y, 5, seed=0)), x.name
    same = x.responses == y.responses
    assert same == (x.name != "pilot1_exp2"), x.name
    if x.name == "pilot1_exp2":
        assert [{k: v for k, v in r.items() if k != "second"} for r in x.responses] == list(y.responses)
    print(x.name, x.n, "link", x.link.name, "->", y.link.name, "| responses identical" if same else "| second measure removed")
print("corpus_drop2: only pilot1_exp2 differs; units and folds identical")
EOF
echo "end $(date -Is)"
