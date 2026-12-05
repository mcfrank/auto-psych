"""Two local variants' MAP-CV scores compared: the difference per block family and pooled, with unit-clustered SEs.

    uv run python scripts/rsa/challenge/compare_local.py <corpus.json> <fits dir> <base> <other> [<other> ...]
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastcv import Scorer, families  # noqa: E402

corpus, fits, base, *others = sys.argv[1:]
sc = Scorer(Path(corpus))
load = lambda n: sc.my_unit_sums(dict(np.load(Path(fits) / f"{n}.npz")))
b = load(base)
for o in others:
    c = sc.compare(load(o), b)
    fam = families([s for s in c if s != "pooled"])
    print(f"{o[:34]:35s} - {base[:20]}: {c['pooled'][0]:+7.1f} ({c['pooled'][0] / c['pooled'][1]:+.1f} SE) | "
          + "  ".join(f"{k} {sum(c[s][0] for s in ss):+.0f}" for k, ss in fam.items()))
