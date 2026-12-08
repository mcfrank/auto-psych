"""Seed 0 (fits_clean) against seed 1 (fits_seed1) for each theory refit at seed 1: per-study and pooled scores over
plain RSA, and the entry's difference (unit-clustered SE) from each seed's fit: all / no production / choice-only.
Aggregates only. Run from repo_challenge: python compare_seeds.py <WD>"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/rsa/open_compute_checks")
from rsa_grid import study_scores, study_labels
from src.models.clustered_se import cluster_dse
from src.rsa_open.loop.fitting import read_corpus
WD = Path(sys.argv[1]); blocks = read_corpus(WD / "corpus_drop2.json")
block_of = {s: b.name for b in blocks for s in set(study_labels(b))}
E, REF = "challenge_similar_crowd_noisy_speaker", "grid_d1_nosal_bool_nocost"
sc = lambda d, n: study_scores(dict(np.load(WD / d / f"{n}.npz")), blocks)
SE_, SR = sc("fits_clean", E), sc("fits_clean", REF)
CHOICE = {"E", "closed", "s1_fixed"}
SUB = {"all": lambda s: True, "no_production": lambda s: block_of[s] != "s1_open_exp3", "choice_only": lambda s: block_of[s] in CHOICE}
out = {}
for f in sorted((WD / "fits_seed1").glob("*.npz")):
    n = f.stem; r = {}
    for seed, d in (("seed0", "fits_clean"), ("seed1", "fits_seed1")):
        S = sc(d, n); j = json.loads((WD / d / f"{n}.json").read_text())
        per = {s: round(float(S[s][0].sum() - SR[s][0].sum()), 1) for s in S}
        diffs = {}
        for k, keep in SUB.items():
            t = v = 0.0
            for s in S:
                if keep(s):
                    m, u = SE_[s]; t += float(m.sum() - S[s][0].sum()); v += float(cluster_dse(m, S[s][0], u)) ** 2
            diffs[k] = [round(t, 1), round(v ** .5, 1)]
        per_entry = {s: [round(float(SE_[s][0].sum() - S[s][0].sum()), 1), round(float(cluster_dse(SE_[s][0], S[s][0], SE_[s][1])), 1)] for s in S}
        r[seed] = {"converged": j["converged"], "folds_converged": [f["converged"] for f in j["folds"]], "hours": round(j["seconds"] / 3600, 2),
                   "pooled_over_rsa": round(sum(per.values()), 1), "per_study_over_rsa": per, "entry_minus": diffs, "entry_minus_per_study": per_entry}
    r["seed1_minus_seed0_per_study"] = {s: round(r["seed1"]["per_study_over_rsa"][s] - r["seed0"]["per_study_over_rsa"][s], 1) for s in r["seed0"]["per_study_over_rsa"]}
    out[n] = r
    print(n[:40], {k: (r[k]["converged"], r[k]["pooled_over_rsa"], r[k]["entry_minus"]) for k in ("seed0", "seed1")})
    print("   largest seed shifts:", sorted(r["seed1_minus_seed0_per_study"].items(), key=lambda kv: -abs(kv[1]))[:6])
json.dump(out, open(WD / "compare_seeds.json", "w"), indent=1)
