"""The official scoring procedure on the local corpus: grouped 5-fold cross-validation with NUTS.

    uv run python scripts/rsa/challenge/nuts_cv.py <corpus.json> <theory.py> <out dir> [--warmup 500 --samples 500]

The same fit and held-out score as `rsa_grid.py fit` (`fit_corpus`, `heldout_lpd`: 4 chains, dense mass matrix,
target acceptance 0.9), on the official folds (replayed from the official index, so a unit sits in the fold it has
on Sherlock). What differs from the official run: the corpus lacks Mayn & Demberg 2022 and 2023 (no licence at the
time of the challenge, so never fetched here), and the default here is 500 + 500 iterations per chain where Sherlock ran 1000 + 1000.

Writes `<name>.nuts.npz` (per-trial out-of-fold lpd, local trial order) and `<name>.nuts.json` (each fold's
convergence and posterior summaries), after every fold.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/rsa/open_compute_checks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("theory", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args(argv)

    from fastcv import Scorer
    from rsa_grid import fold_summary
    from src.rsa.fit import FitSettings
    from src.rsa_open.corpus import fit_corpus, heldout_lpd
    from src.rsa_open.fit import TheoryModel

    sc = Scorer(a.corpus)
    theory = TheoryModel(a.theory, name=a.theory.stem)
    settings = FitSettings(num_warmup=a.warmup, num_samples=a.samples, num_chains=4, dense_mass=True, seed=0,
                           target_accept=0.9)
    lpd = {b.name: np.full(b.n, np.nan) for b in sc.blocks}
    per_fold, t0 = [], time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in range(a.folds):
        t = time.time()
        train = [b.subset(np.where(sc.folds[b.name] != f)[0]) for b in sc.blocks]
        fitted = fit_corpus(theory, train, settings)
        for b in sc.blocks:
            rows = np.where(sc.folds[b.name] == f)[0]
            if len(rows):
                lpd[b.name][rows] = heldout_lpd(theory, fitted, b.subset(rows))
        per_fold.append({**fold_summary(fitted), "minutes": (time.time() - t) / 60})
        np.savez(a.out / f"{theory.name}.nuts.npz", **lpd)
        (a.out / f"{theory.name}.nuts.json").write_text(json.dumps(
            {"name": theory.name, "converged": all(p["converged"] for p in per_fold), "folds_done": f + 1,
             "seconds": time.time() - t0,
             "settings": {"warmup": a.warmup, "samples": a.samples, "chains": 4, "target_accept": 0.9, "folds": a.folds},
             "folds": per_fold}, indent=1))
        print(f"[nuts cv] {theory.name} fold {f}: converged {per_fold[-1]['converged']} {per_fold[-1]['problems']}, "
              f"{per_fold[-1]['minutes']:.1f} min", flush=True)
    print("NUTS_CV_DONE", flush=True)


if __name__ == "__main__":
    main()
