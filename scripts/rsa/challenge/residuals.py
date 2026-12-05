"""Where a theory still mispredicts choices: per study and display, people's class shares against the theory's (at
its MAP on all the local corpus), ranked by excess loss over a perfect prediction, n * KL(people || theory).

    uv run python scripts/rsa/challenge/residuals.py <corpus.json> <theory.py> [--blocks E,closed,s1_fixed] [--top 30]

A development tool (in-sample, MAP): it shows what kind of display a mechanism is missing for.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastcv import Scorer  # noqa: E402


def display_table(sc: Scorer, theory_path: Path, blocks):
    import jax.numpy as jnp

    from src.rsa_open.fit import TheoryModel, pointwise_log_lik

    res = sc.fit(theory_path, restarts=0, verbose=False)
    theory = TheoryModel(Path(theory_path), name=Path(theory_path).stem)
    tp = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in res["params"].items() if "@" not in k}
    rows = []
    for b in sc.blocks:
        if b.name not in blocks or b.link.name != "choice":
            continue
        flat = {k: np.asarray([v], dtype=np.float32) for k, v in res["params"].items() if "@" not in k}
        for k in b.link.params:
            flat[k] = np.asarray([b.fixed_params[k] if k in b.fixed_params else res["params"][b.param(k)]], dtype=np.float32)
        ll = pointwise_log_lik(theory, b.link, b.data, flat)[0]
        data = b.data
        offsets = np.cumsum([0] + [len(c) for c in data.counts])
        g_of = np.searchsorted(offsets, data.trial_pattern, side="right") - 1
        latent = [np.asarray(theory.group_probs(tp, grp)) for grp in data.groups]
        cells = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
        for i in range(b.n):
            g = int(g_of[i])
            p = int(data.trial_pattern[i] - offsets[g])
            d = int(data.pattern_display[g][p])
            cls = int(np.asarray(data.encoded[g]["cls"])[p])
            c = cells[(sc.studies[b.name][i], g, d)][cls]
            c[0] += 1
            c[1] = float(ll[i])
        for (study, g, d), by_cls in cells.items():
            grp = data.groups[g]
            n = sum(c[0] for c in by_cls.values())
            excess = sum(c[0] * (np.log(c[0] / n) - c[1]) for c in by_cls.values())
            lex = np.asarray(grp.arrays.lex[d])
            sink = np.asarray(grp.arrays.is_sink[d])
            classes = np.asarray(grp.classes[d])
            objs = ["".join(str(int(v)) for v in lex[sink == 0][:, o]) for o in range(lex.shape[1])]
            extra = ""
            if float(np.asarray(grp.arrays.has_familiarization[d])):
                extra += " fam=" + ",".join(f"{v:.2f}" for v in np.asarray(grp.arrays.familiarization[d]))
            if np.asarray(grp.arrays.grayscale[d]).any():
                extra += " gray=" + "".join(str(int(v)) for v in np.asarray(grp.arrays.grayscale[d]))
            if float(np.asarray(grp.arrays.valence[d])):
                extra += f" val={int(np.asarray(grp.arrays.valence[d]))}"
            word = "prior" if float(np.asarray(grp.arrays.is_prior[d])) else f"w{int(np.asarray(grp.arrays.utterance[d]))}"
            shares = {}
            for cls in sorted(set(classes.tolist())):
                members = np.where(classes == cls)[0]
                shares[objs[cls] + (f"x{len(members)}" if len(members) > 1 else "")] = (
                    by_cls[cls][0] / n if cls in by_cls else 0.0,
                    float(latent[g][d][members].sum()),
                    float(np.exp(by_cls[cls][1])) if cls in by_cls else float("nan"))
            rows.append(dict(study=study, n=n, excess=float(excess), word=word, objects=" ".join(objs), extra=extra,
                             shares=shares))
    return rows, res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("theory", type=Path)
    ap.add_argument("--blocks", default="E,closed,s1_fixed")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args(argv)
    sc = Scorer(a.corpus)
    rows, res = display_table(sc, a.theory, a.blocks.split(","))
    by_study = defaultdict(float)
    for r in rows:
        by_study[r["study"]] += r["excess"]
    print("excess loss over a perfect prediction, by study: "
          + ", ".join(f"{s} {v:.0f}" for s, v in sorted(by_study.items(), key=lambda kv: -kv[1])))
    print(f"total {sum(by_study.values()):.0f} over {len(rows)} (study, display) cells; top {a.top}:")
    for r in sorted(rows, key=lambda r: -r["excess"])[:a.top]:
        cells = "  ".join(f"{k}: {h:.2f}/{t:.2f}({p:.2f})" for k, (h, t, p) in r["shares"].items())
        print(f"{r['excess']:6.1f} n={r['n']:<4d} {r['study'][:14]:14s} {r['word']:5s} [{r['objects']}]{r['extra']}  {cells}")
    print("   (class: people / theory's listener (after the link))")


if __name__ == "__main__":
    main()
