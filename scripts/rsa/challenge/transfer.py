"""Leave one block out: does a theory's fit carry to a study its parameters never saw?

    uv run python scripts/rsa/challenge/transfer.py <corpus.json> <theory.py> --out <dir> [--only <block>] [--assign-folds]

For each block X of the local corpus (the literature, the closed campaign, each open-campaign experiment, the fixed
chain):

1. the theory's parameters are fitted (MAP) to every other block, with those blocks' link parameters;
2. on X, the theory's parameters stay at those values and only X's link parameters are fitted, on four of X's five
   folds (the official folds), and the held-out fold is scored.

So a block's score uses nothing of that block for the theory itself: only the link (temperature, lapse, the rating
scale's cut points, ...) is tuned to it, as it must be for any new response format. Writes `<name>.transfer.npz`
(per-trial log probability, local trial order) and `<name>.transfer.json` (each block's theory parameters).

A development check with quick MAP fits, like `fastcv.py`; the theory was still *designed* with every block in view.
`--only` leaves out just the named block(s) (comma-separated); `--assign-folds` takes the folds from `assign_folds`
itself, for a corpus the committed index does not describe (the complete corpus on Sherlock, or one with a new block).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastcv import FOLDS, Scorer  # noqa: E402


def transfer(sc: Scorer, theory_path: Path, maxiter: int = 400, only=None) -> dict:
    import jax
    import jax.numpy as jnp
    from numpyro.distributions.transforms import biject_to
    from scipy.optimize import minimize

    from src.rsa_open.fit import TheoryModel, pattern_log_lik, share_displays

    t0 = time.time()
    theory = TheoryModel(Path(theory_path), name=Path(theory_path).stem)
    parts = [(b.link, b.data) for b in sc.blocks]
    shared = share_displays(parts)
    for s in shared:
        theory.module(s.group.shape)
    sites = [(k, d, None, k) for k, d in theory.params.items()]
    for p, b in enumerate(sc.blocks):
        sites += [(b.param(k), d, p, k) for k, d in b.free_link_params.items()]
    transforms = [biject_to(d.support) for _, d, _, _ in sites]
    owner = np.asarray([-1 if p is None else p for _, _, p, _ in sites])

    def patterns(z):
        x = [t(z[i]) for i, t in enumerate(transforms)]
        tp = {k: x[i] for i, (_, _, p, k) in enumerate(sites) if p is None}
        lps = [dict(b.fixed_params) for b in sc.blocks]
        for i, (_, _, p, k) in enumerate(sites):
            if p is not None:
                lps[p][k] = x[i]
        lps = [{k: jnp.asarray(v) for k, v in lp.items()} for lp in lps]
        logp = sum(d.log_prob(x[i]) + t.log_abs_det_jacobian(z[i], x[i])
                   for i, ((_, d, _, _), t) in enumerate(zip(sites, transforms)))
        out = {}
        for s in shared:
            latent = (theory.group_speaker if s.side == "speaker" else theory.group_probs)(tp, s.group)
            for p, g, rows in s.members:
                link, data = parts[p]
                out[(p, g)] = pattern_log_lik(link, latent[rows], lps[p], data, g)
        return [jnp.concatenate([out[(p, g)] for g in range(len(parts[p][1].groups))])
                for p in range(len(parts))], logp

    def loss(z, weights):
        ll, logp = patterns(z)
        return -(sum(jnp.sum(w * v) for w, v in zip(weights, ll)) + logp)

    vg = jax.jit(jax.value_and_grad(loss))
    pat = jax.jit(lambda z: patterns(z)[0])
    tpat = [np.asarray(b.data.trial_pattern) for b in sc.blocks]
    npat = [b.data.n_patterns for b in sc.blocks]

    def weights(keep):  # keep: per block, a boolean per trial
        return [jnp.asarray(np.bincount(tp[k], minlength=n).astype(np.float32)) for tp, n, k in zip(tpat, npat, keep)]

    def optimise(z0, w, free):
        free = np.asarray(free, dtype=bool)

        def f(v):
            z = np.array(z0, dtype=np.float64)
            z[free] = v
            val, g = vg(jnp.asarray(z, dtype=jnp.float32), w)
            val, g = float(val), np.asarray(g, dtype=np.float64)[free]
            if not np.isfinite(val) or not np.all(np.isfinite(g)):
                return 1e30, np.zeros_like(g)
            return val, g
        r = minimize(f, np.asarray(z0, dtype=np.float64)[free], jac=True, method="L-BFGS-B",
                     options={"maxiter": maxiter, "maxcor": 30, "ftol": 1e-10, "gtol": 1e-6})
        z = np.array(z0, dtype=np.float64)
        z[free] = r.x
        return z

    key = jax.random.PRNGKey(0)
    med = [np.median(np.asarray(d.sample(jax.random.fold_in(key, i), (201,)))) for i, (_, d, _, _) in enumerate(sites)]
    start = np.asarray([float(t.inv(jnp.asarray(m))) for t, m in zip(transforms, med)])
    everything = np.ones(len(sites), dtype=bool)
    z_all = optimise(start, weights([np.ones(b.n, dtype=bool) for b in sc.blocks]), everything)
    lpd = {b.name: np.full(b.n, np.nan) for b in sc.blocks if only is None or b.name in only}
    record = {}
    for x, bx in enumerate(sc.blocks):
        if bx.name not in lpd:
            continue
        others = [np.full(b.n, p != x) for p, b in enumerate(sc.blocks)]
        z_rest = optimise(z_all, weights(others), everything)  # theory parameters from the other blocks
        for f in range(FOLDS):
            keep = [(sc.folds[b.name] != f) if p == x else np.zeros(b.n, dtype=bool) for p, b in enumerate(sc.blocks)]
            z = optimise(z_rest, weights(keep), owner == x)  # only X's link parameters move
            test = sc.folds[bx.name] == f
            lpd[bx.name][test] = np.asarray(pat(jnp.asarray(z, dtype=jnp.float32))[x])[tpat[x]][test]
        record[bx.name] = {k: round(float(transforms[i](jnp.asarray(z_rest[i], dtype=jnp.float32))), 4)
                           for i, (k, _, p, _) in enumerate(sites) if p is None}
        print(f"[transfer] {theory.name}: {bx.name} left out, {lpd[bx.name].sum():.1f}; theory parameters "
              + ", ".join(f"{k} {v:.3g}" for k, v in record[bx.name].items()) + f" ({time.time() - t0:.0f}s)", flush=True)
    return {"name": theory.name, "lpd": lpd, "theory_params_without_block": record, "seconds": time.time() - t0}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("theory", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default=None, help="comma-separated blocks to leave out (default: each in turn)")
    ap.add_argument("--assign-folds", action="store_true")
    a = ap.parse_args(argv)
    sc = Scorer(a.corpus, assign=a.assign_folds)
    only = a.only.split(",") if a.only else None
    if only and set(only) - {b.name for b in sc.blocks}:
        raise ValueError(f"no such block: {sorted(set(only) - {b.name for b in sc.blocks})}")
    res = transfer(sc, a.theory, only=only)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / f"{res['name']}.transfer.npz", **res["lpd"])
    (a.out / f"{res['name']}.transfer.json").write_text(json.dumps(
        {k: v for k, v in res.items() if k != "lpd"} | {"total": float(sum(v.sum() for v in res["lpd"].values()))}, indent=1))
    print(f"[transfer] {res['name']}: total {sum(v.sum() for v in res['lpd'].values()):.1f} in {res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
