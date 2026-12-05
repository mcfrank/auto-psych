"""A fast stand-in for the grid study's scoring, for developing a theory: grouped 5-fold cross-validation on the
challenge's local corpus with each fold fitted by **MAP** (L-BFGS on the unconstrained posterior), not NUTS.

    uv run python scripts/rsa/challenge/fastcv.py <corpus.json> <theory.py> --out <dir> [--rivals a,b,...]

- The same likelihood as the campaign's fits (`src.rsa_open.fit`: the theory once per distinct display, the links'
  pattern log-likelihoods), compiled once per theory; a fold is a weight on each response pattern.
- The **official folds**: `src.rsa_open.corpus.assign_folds` replayed on the official corpus's unit names and sizes
  (`data/rsa_open/grid/all_studies/per_trial/index.json.gz`), with the random draws its two missing sources (Mayn &
  Demberg 2022, 2023) consumed, so a unit is held out here with the units it was held out with on Sherlock.
- Scores are out-of-fold log densities at the fold's MAP (the official ones average over the posterior), summed per
  unit, and compared with any theory's official per-trial scores, per study, with the unit-clustered SE.

An estimate for development only: the official score is the Sherlock fit (NUTS, all 23 studies).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/rsa/open_compute_checks"))
import src.rsa_open  # noqa: E402,F401

OFFICIAL = REPO / "data/rsa_open/grid/all_studies/per_trial"
REFERENCE = "grid_d1_nosal_bool_nocost"
FOLDS = 5


def norm_unit(u: str) -> str:
    u = re.sub(r"\|utterance\|(\d+)(\||$)", r"|utterance|\1.0\2", u.split(":", 1)[1])
    return u[:-4] if u.endswith("|nan") else u


def official_folds(index: Dict, block_name: str) -> Dict[str, int]:
    """normalized unit -> fold, exactly as `assign_folds(block, 5, seed=0)` gave on the official corpus."""
    b = index["blocks"][block_name]
    units = np.asarray(b["trial_unit"])
    sources = np.asarray([u.split(":", 1)[0] for u in units])
    hidden = defaultdict(int)  # the restricted sources: only their unit counts matter to the random stream
    for u in b["unit_sum_names"]:
        hidden[u.split(":", 1)[0]] += 1
    rng = np.random.default_rng([0, sum(block_name.encode())])
    fold_of = {}
    for src in sorted(set(sources) | set(hidden)):
        if src in hidden:
            rng.permutation(hidden[src])
            continue
        names, sizes = np.unique(units[sources == src], return_counts=True)
        order = rng.permutation(len(names))
        load = np.zeros(FOLDS)
        for i in sorted(order, key=lambda i: -sizes[i]):
            f = int(np.argmin(load))
            fold_of[norm_unit(names[i])] = f
            load[f] += sizes[i]
    return fold_of


class Scorer:
    def __init__(self, corpus: Path, assign: bool = False):
        """``assign``: take each block's folds from `assign_folds` itself, for a corpus the official index does not
        describe (the complete corpus on Sherlock, or one with a further block); no official scores then."""
        from rsa_grid import study_labels
        from src.rsa_open.loop.fitting import read_corpus

        self.blocks = read_corpus(corpus)
        self.units, self.studies, self.folds = {}, {}, {}
        if assign:
            from src.rsa_open.corpus import assign_folds

            for b in self.blocks:
                self.units[b.name] = np.asarray(b.units)
                self.studies[b.name] = study_labels(b)
                self.folds[b.name] = assign_folds(b, FOLDS, seed=0)
            return
        self.index = json.load(gzip.open(OFFICIAL / "index.json.gz", "rt"))
        for b in self.blocks:
            fold_of = official_folds(self.index, b.name)
            self.units[b.name] = np.asarray([norm_unit(u) for u in b.units])
            self.studies[b.name] = study_labels(b)
            self.folds[b.name] = np.asarray([fold_of[u] for u in self.units[b.name]])

    # ---------- the official scores of any theory, per (study, unit) ----------
    def official_unit_sums(self, name: str) -> Dict[tuple, float]:
        z = dict(np.load(OFFICIAL / f"{name}.npz"))
        out = defaultdict(float)
        for b in self.blocks:
            ix = self.index["blocks"][b.name]
            study = np.asarray(ix["trial_study"])
            for s, u, v in zip(study, ix["trial_unit"], z[b.name]):
                out[(b.name, s, norm_unit(u))] += float(v)
        return out

    def my_unit_sums(self, lpd: Dict[str, np.ndarray]) -> Dict[tuple, float]:
        out = defaultdict(float)
        for b in self.blocks:
            for s, u, v in zip(self.studies[b.name], self.units[b.name], lpd[b.name]):
                out[(b.name, s, u)] += float(v)
        return out

    # ---------- the fit ----------
    def fit(self, theory_path: Path, restarts: int = 2, maxiter: int = 400, verbose: bool = True) -> Dict:
        import jax
        import jax.numpy as jnp
        from numpyro.distributions.transforms import biject_to
        from scipy.optimize import minimize

        from src.rsa_open.fit import TheoryModel, pattern_log_lik, share_displays

        t0 = time.time()
        theory = TheoryModel(Path(theory_path), name=Path(theory_path).stem)
        parts = [(b.link, b.data) for b in self.blocks]
        shared = share_displays(parts)
        for s in shared:
            theory.module(s.group.shape)
        sites = [(k, d, None, k) for k, d in theory.params.items()]
        for p, b in enumerate(self.blocks):
            sites += [(b.param(k), d, p, k) for k, d in b.free_link_params.items()]
        names = [s[0] for s in sites]
        transforms = [biject_to(d.support) for _, d, _, _ in sites]

        def unpack(z):
            x = [t(z[i]) for i, t in enumerate(transforms)]
            tp = {k: x[i] for i, (_, _, p, k) in enumerate(sites) if p is None}
            lps = [dict(b.fixed_params) for b in self.blocks]
            for i, (_, _, p, k) in enumerate(sites):
                if p is not None:
                    lps[p][k] = x[i]
            lps = [{k: jnp.asarray(v) for k, v in lp.items()} for lp in lps]
            logp = sum(d.log_prob(x[i]) + t.log_abs_det_jacobian(z[i], x[i])
                       for i, ((_, d, _, _), t) in enumerate(zip(sites, transforms)))
            return tp, lps, logp

        def patterns(z):
            tp, lps, logp = unpack(z)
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
        tpat = [np.asarray(b.data.trial_pattern) for b in self.blocks]
        npat = [b.data.n_patterns for b in self.blocks]

        def weights(fold):
            return [jnp.asarray(np.bincount(tp[self.folds[b.name] != fold], minlength=n).astype(np.float32))
                    for b, tp, n in zip(self.blocks, tpat, npat)]

        def optimise(z0, w):
            def f(z):
                v, g = vg(jnp.asarray(z, dtype=jnp.float32), w)
                v, g = float(v), np.asarray(g, dtype=np.float64)
                if not np.isfinite(v) or not np.all(np.isfinite(g)):
                    return 1e30, np.zeros_like(g)
                return v, g
            r = minimize(f, np.asarray(z0, dtype=np.float64), jac=True, method="L-BFGS-B",
                         options={"maxiter": maxiter, "maxcor": 30, "ftol": 1e-10, "gtol": 1e-6})
            return r.x, float(r.fun), int(r.nit)

        key = jax.random.PRNGKey(0)
        med = [np.median(np.asarray(d.sample(jax.random.fold_in(key, i), (201,)))) for i, (_, d, _, _) in enumerate(sites)]
        starts = [np.asarray([float(t.inv(jnp.asarray(m))) for t, m in zip(transforms, med)])]
        rng = np.random.default_rng(0)
        starts += [starts[0] + rng.normal(0, 1.0, len(sites)) for _ in range(restarts)]
        full_w = weights(-1)
        runs = [optimise(z0, full_w) for z0 in starts]
        z_full, nlp_full, _ = min(runs, key=lambda r: r[1])
        if verbose:
            print(f"[fastcv] {theory.name}: {len(sites)} parameters ({len(theory.params)} theory), compile+full fit "
                  f"{time.time() - t0:.0f}s; -log posterior at {len(starts)} starts: "
                  + ", ".join(f"{r[1]:.1f}" for r in runs), flush=True)
        lpd = {b.name: np.empty(b.n) for b in self.blocks}
        fold_nlp = []
        for f in range(FOLDS):
            z, nlp, _ = optimise(z_full, weights(f))
            fold_nlp.append(nlp)
            ll = [np.asarray(v) for v in pat(jnp.asarray(z, dtype=jnp.float32))]
            for b, v, tp in zip(self.blocks, ll, tpat):
                test = self.folds[b.name] == f
                lpd[b.name][test] = v[tp][test]
        x_full = [float(t(jnp.asarray(z_full[i], dtype=jnp.float32))) for i, t in enumerate(transforms)]
        return {"name": theory.name, "lpd": lpd, "params": dict(zip(names, x_full)), "neg_log_post": nlp_full,
                "start_spread": float(max(r[1] for r in runs) - nlp_full), "seconds": time.time() - t0,
                "n_theory_params": len(theory.params)}

    # ---------- the scoreboard ----------
    def compare(self, mine: Dict[tuple, float], rival: Dict[tuple, float]) -> Dict[str, tuple]:
        """study -> (difference mine - rival, unit-clustered SE); and "pooled" (SEs combined as independent)."""
        by = defaultdict(list)
        for key, v in mine.items():
            by[key[1]].append(v - rival[key])
        out = {}
        for s, d in by.items():
            d = np.asarray(d)
            out[s] = (float(d.sum()), float(np.sqrt(len(d) * np.var(d))))
        out["pooled"] = (sum(v[0] for v in out.values()), float(np.sqrt(sum(v[1] ** 2 for v in out.values()))))
        return out


def families(studies) -> Dict[str, List[str]]:
    fam = defaultdict(list)
    for s in studies:
        fam["closed" if s.startswith("closed_") else "s1_fixed" if s.startswith("s1_fixed") else
            s if s.startswith(("pilot1", "s1_open")) else "literature"].append(s)
    return fam


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("theory", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rivals", default="grid_d1_lstsingleton_bool_nocost,closed_c1e2_contrastive_extremity_noisy_speaker,"
                                        "cons_d2_dup_rich_emp_sur_red_asp_int_avo_comp_conf_bind_att")
    ap.add_argument("--restarts", type=int, default=2)
    a = ap.parse_args(argv)
    sc = Scorer(a.corpus)
    res = sc.fit(a.theory, restarts=a.restarts)
    mine = sc.my_unit_sums(res["lpd"])
    a.out.mkdir(parents=True, exist_ok=True)
    name = res["name"]
    np.savez_compressed(a.out / f"{name}.npz", **res["lpd"])
    ref = sc.compare(mine, sc.official_unit_sums(REFERENCE))
    fam = families([s for s in ref if s != "pooled"])
    record = {"name": name, "params": res["params"], "seconds": res["seconds"], "start_spread": res["start_spread"],
              "n_theory_params": res["n_theory_params"], "vs_plain_rsa": {s: v for s, v in ref.items()}, "vs": {}}
    print(f"[fastcv] {name}: pooled {ref['pooled'][0]:+.0f} over plain RSA (local MAP-CV, {len(ref) - 1} studies); "
          f"start spread {res['start_spread']:.1f}; {res['seconds']:.0f}s")
    print("   by family vs plain RSA: " + "  ".join(f"{k} {sum(ref[s][0] for s in ss):+.0f}" for k, ss in fam.items()))
    for r in [x for x in a.rivals.split(",") if x]:
        c = sc.compare(mine, sc.official_unit_sums(r))
        record["vs"][r] = c
        print(f"   vs {r[:44]:45s} {c['pooled'][0]:+7.0f} ({c['pooled'][0] / c['pooled'][1]:+.1f} SE) | "
              + "  ".join(f"{k} {sum(c[s][0] for s in ss):+.0f}" for k, ss in fam.items()))
    print("   theory params: " + ", ".join(f"{k} {v:.3g}" for k, v in res["params"].items() if "@" not in k))
    (a.out / f"{name}.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
