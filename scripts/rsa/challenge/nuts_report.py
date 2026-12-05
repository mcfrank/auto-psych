"""Summarise a local NUTS cross-validation (`nuts_cv.py`): convergence per fold, the theory's posterior per fold, and
its out-of-fold score per block next to the quick MAP scorer's.

    uv run python scripts/rsa/challenge/nuts_report.py <corpus.json> <name.nuts.json> <name.nuts.npz> <name.npz (MAP)>

Prints markdown.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastcv import REFERENCE, Scorer  # noqa: E402


def main(corpus: Path, record: Path, nuts: Path, quick: Path) -> None:
    sc = Scorer(corpus)
    j = json.loads(record.read_text())
    s = j["settings"]
    print(f"{j['folds_done']} of {s['folds']} folds, {s['chains']} chains of {s['warmup']} + {s['samples']} iterations, "
          f"target acceptance {s['target_accept']}; {j['seconds'] / 60:.0f} minutes; every fold converged: {j['converged']}\n")
    theory = [k for k in j["folds"][0]["params"] if "@" not in k]
    print("| fold | converged | largest R-hat | smallest bulk ESS | minutes | " + " | ".join(f"`{k}`" for k in theory) + " |")
    print("|---|---|---:|---:|---:|" + "---:|" * len(theory))
    for i, f in enumerate(j["folds"]):
        ps = f["params"]
        print(f"| {i} | {'yes' if f['converged'] else 'no: ' + '; '.join(f['problems'])} | "
              f"{max(p['r_hat'] for p in ps.values()):.2f} | {min(p['ess_bulk'] for p in ps.values()):.0f} | "
              f"{f['minutes']:.0f} | " + " | ".join(f"{ps[k]['mean']:.2f}" for k in theory) + " |")
    a, b = dict(np.load(nuts)), dict(np.load(quick))
    if any(np.isnan(v).any() for v in a.values()):
        print("\n(the cross-validation is not finished: no totals)")
        return
    ref = sc.official_unit_sums(REFERENCE)
    plain = {blk.name: sum(v for k, v in ref.items() if k[0] == blk.name) for blk in sc.blocks}
    print("\n| block | trials | NUTS | quick MAP | NUTS - MAP | NUTS gain over plain RSA (official) |")
    print("|---|---:|---:|---:|---:|---:|")
    for blk in sc.blocks:
        n = blk.name
        print(f"| {n} | {blk.n} | {a[n].sum():.0f} | {b[n].sum():.0f} | {a[n].sum() - b[n].sum():+.1f} | {a[n].sum() - plain[n]:+.0f} |")
    ta, tb = sum(v.sum() for v in a.values()), sum(v.sum() for v in b.values())
    print(f"| **all** | {sum(blk.n for blk in sc.blocks)} | {ta:.0f} | {tb:.0f} | {ta - tb:+.1f} | **{ta - sum(plain.values()):+.0f}** |")


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:5]))
