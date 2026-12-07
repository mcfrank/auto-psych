"""Entry minus closed_c0e1 / closed_c0e2 with unit-clustered SE (all / no production / choice-only). Aggregates only."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/rsa/open_compute_checks")
from rsa_grid import study_scores, study_labels
from src.models.clustered_se import cluster_dse
from src.rsa_open.loop.fitting import read_corpus
WD = Path(sys.argv[1]); fits = WD / "fits_clean"
blocks = read_corpus(WD / "corpus_drop2.json")
block_of = {s: b.name for b in blocks for s in set(study_labels(b))}
E = "challenge_similar_crowd_noisy_speaker"
T = ["closed_c0e1_candidate_load_codability_listener", "closed_c0e2_prototype_typicality_bounded_listener"]
S = {n: study_scores(dict(np.load(fits / f"{n}.npz")), blocks) for n in [E] + T}
CHOICE = {"E", "closed", "s1_fixed"}
def diff(b, keep):
    t = v = 0.0
    for s in S[E]:
        if not keep(s): continue
        mine, units = S[E][s]; other = S[b][s][0]
        t += float(mine.sum() - other.sum()); v += float(cluster_dse(mine, other, units)) ** 2
    return [round(t, 1), round(v ** .5, 1)]
out = {b: {"all": diff(b, lambda s: True), "no_production": diff(b, lambda s: block_of[s] != "s1_open_exp3"),
           "choice_only": diff(b, lambda s: block_of[s] in CHOICE)} for b in T}
json.dump(out, open(WD / "se_new.json", "w"), indent=1); print(json.dumps(out))
