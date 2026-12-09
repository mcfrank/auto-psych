"""Preliminary: the entry's difference from each finished clean fit, pooled and per study, unit-clustered SE."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/rsa/open_compute_checks")
from rsa_grid import study_scores
from src.models.clustered_se import cluster_dse
from src.rsa_open.loop.fitting import read_corpus

WD = Path(sys.argv[1]); fits = WD / "fits_clean"
blocks = read_corpus(WD / "corpus_drop2.json")
ENTRY = "challenge_similar_crowd_noisy_speaker"
REF = "grid_d1_nosal_bool_nocost"
names = sorted(p.stem for p in fits.glob("*.npz"))
S = {n: study_scores(dict(np.load(fits / f"{n}.npz")), blocks) for n in names}
studies = list(S[REF])
CHOICE = {"E", "closed", "s1_fixed"}
block_of = {}
for b in blocks:
    from rsa_grid import study_labels
    for s in set(study_labels(b)): block_of[s] = b.name
def diff(n, keep):
    tot, var, per = 0.0, 0.0, {}
    for s in studies:
        if not keep(s): continue
        mine, units = S[ENTRY][s]; other = S[n][s][0]
        d = float(mine.sum() - other.sum()); se = float(cluster_dse(mine, other, units))
        per[s] = (round(d, 1), round(se, 1)); tot += d; var += se ** 2
    return round(tot, 1), round(var ** 0.5, 1), per
pooled = {n: sum(float(S[n][s][0].sum() - S[REF][s][0].sum()) for s in studies) for n in names}
out = {"studies": studies, "block_of": block_of, "pooled_vs_rsa": {n: round(v, 1) for n, v in sorted(pooled.items(), key=lambda x: -x[1])},
       "converged": {n: json.loads((fits / f"{n}.json").read_text())["converged"] for n in names}, "entry_minus": {}}
for n in names:
    if n == ENTRY: continue
    out["entry_minus"][n] = {"all": diff(n, lambda s: True),
                             "no_production": diff(n, lambda s: block_of[s] != "s1_open_exp3"),
                             "choice_only": diff(n, lambda s: block_of[s] in CHOICE)}
json.dump(out, open(WD / "prelim_compare.json", "w"), indent=1)
print(json.dumps({"pooled_vs_rsa": out["pooled_vs_rsa"]}, indent=0))
for n, v in out["entry_minus"].items(): print(n[:50], "all", v["all"][:2], "noprod", v["no_production"][:2], "choice", v["choice_only"][:2])
