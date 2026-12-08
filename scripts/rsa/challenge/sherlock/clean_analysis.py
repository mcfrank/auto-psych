"""Numbers for RSA_GRID_CLEAN_REPORT.md and the challenge scoring report (aggregates only; no unit names).
Run from repo_challenge: python clean_analysis.py <WD> <nov_dir> [<fits dir name> <output name>]"""
import sys, json, glob, os
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/rsa/open_compute_checks")
from rsa_grid import study_scores, study_labels
from src.models.clustered_se import cluster_dse
from src.rsa_open.loop.fitting import read_corpus
from src.rsa_open.complexity import measure

WD = Path(sys.argv[1]); NOV = Path(sys.argv[2])
fits = WD / (sys.argv[3] if len(sys.argv) > 3 else "fits_clean")  # fits_counted: the second-seed rule applied
OUT = WD / (sys.argv[4] if len(sys.argv) > 4 else "clean_analysis.json")
blocks = read_corpus(WD / "corpus_drop2.json")
ENTRY, CONTROL, REF = "challenge_similar_crowd_noisy_speaker", "challenge_control_c1e2_own_speaker", "grid_d1_nosal_bool_nocost"
names = sorted(p.stem for p in fits.glob("*.npz"))
S = {n: study_scores(dict(np.load(fits / f"{n}.npz")), blocks) for n in names}
J = {n: json.loads((fits / f"{n}.json").read_text()) for n in names}
studies = list(S[REF])
block_of = {s: b.name for b in blocks for s in set(study_labels(b))}
grid = [n for n in names if n.startswith("grid_")]
out = {"studies": studies, "block_of": block_of}

# 1. convergence, per fold: worst r_hat, min ess, bad params, problems
conv = {}
for n in names:
    folds = []
    for f in J[n]["folds"]:
        p = f["params"]
        bad = sorted(k for k, v in p.items() if v["r_hat"] > 1.05 or v["ess_bulk"] < 100)
        folds.append({"converged": f["converged"], "problems": f["problems"], "n_params": len(p), "n_bad": len(bad),
                      "bad_examples": bad[:6], "max_rhat": max(v["r_hat"] for v in p.values()),
                      "min_ess": min(v["ess_bulk"] for v in p.values())})
    conv[n] = {"converged": J[n]["converged"], "hours": round(J[n]["seconds"] / 3600, 2), "folds": folds}
out["convergence"] = conv
# November flags and hours
nov = {}
for n in names:
    f = NOV / f"{n}.json"
    if f.exists():
        d = json.loads(f.read_text()); nov[n] = {"converged": d.get("converged"), "hours": round(d.get("seconds", 0) / 3600, 2)}
out["november"] = nov

# 2. scores vs plain RSA, total and per study; with and without pilot1_exp2
def tot(n, keep=lambda s: True):
    return float(sum(S[n][s][0].sum() - S[REF][s][0].sum() for s in studies if keep(s)))
out["pooled"] = {n: round(tot(n), 1) for n in names}
out["pooled_wo_pilot1_exp2"] = {n: round(tot(n, lambda s: s != "pilot1_exp2"), 1) for n in names}
out["pilot1_exp2_vs_rsa"] = {n: round(tot(n, lambda s: s == "pilot1_exp2"), 1) for n in names}
out["pilot1_exp2_elpd"] = {n: round(float(S[n]["pilot1_exp2"][0].sum()), 1) for n in names}
# each study's best theory and best grid theory (vs plain RSA)
best = {}
for s in studies:
    v = {n: float(S[n][s][0].sum() - S[REF][s][0].sum()) for n in names}
    b = max(v, key=v.get); g = max(grid, key=lambda n: v[n])
    b2 = max((n for n in names if n not in (ENTRY, CONTROL)), key=v.get)
    best[s] = {"best": b, "best_vs_rsa": round(v[b], 1), "best_excl_challenge": b2, "best_excl_challenge_vs_rsa": round(v[b2], 1),
               "best_grid": g, "best_grid_vs_rsa": round(v[g], 1)}
out["best_per_study"] = best

# 3. entry's differences, pooled and per study, all / no production / choice-only
CHOICE = {"E", "closed", "s1_fixed"}
def diff(a, b, keep):
    t, var, per = 0.0, 0.0, {}
    for s in studies:
        if not keep(s): continue
        mine, units = S[a][s]; other = S[b][s][0]
        d = float(mine.sum() - other.sum()); se = float(cluster_dse(mine, other, units))
        per[s] = [round(d, 1), round(se, 1)]; t += d; var += se ** 2
    return {"diff": round(t, 1), "se": round(var ** 0.5, 1), "per_study": per}
best_other = max((n for n in names if n not in (ENTRY, CONTROL)), key=lambda n: out["pooled"][n])
best_grid = max(grid, key=lambda n: out["pooled"][n])
targets = [best_other, "closed_c1e2_contrastive_extremity_noisy_speaker", "cons_d2_dup_rich_emp_sur_red_asp_int_avo_comp_conf_bind_att",
           "fixed2_contrastive_anchor_decision_l2", "fixed3_sole_exclusion_shadowing_heuristic", CONTROL, best_grid, REF]
out["best_other"], out["best_grid"] = best_other, best_grid
out["entry_minus"] = {t: {"all": diff(ENTRY, t, lambda s: True),
                          "no_production": diff(ENTRY, t, lambda s: block_of[s] != "s1_open_exp3"),
                          "choice_only": diff(ENTRY, t, lambda s: block_of[s] in CHOICE)} for t in dict.fromkeys(targets)}
# also against every other theory, all data only (for "clearly positive over best other")
out["entry_minus_all"] = {n: diff(ENTRY, n, lambda s: True)["diff"] for n in names if n != ENTRY}

# 4. complexity
paths = {ENTRY: "data/rsa_open/challenge/submission", CONTROL: "data/rsa_open/challenge/control"}
cx = {}
for n in dict.fromkeys(targets + ["closed_c0e3_boundary_avoidable_ambiguity_listener"]):
    d = Path(paths.get(n, "data/rsa_open/grid/discovered")); f = d / f"{n}.py"
    if not f.exists(): f = WD / "grid36" / f"{n}.py"
    cx[n] = {k: (round(v) if isinstance(v, float) else v) for k, v in measure(f.read_text()).items()}
cx[ENTRY] = {k: (round(v) if isinstance(v, float) else v) for k, v in measure((Path(paths[ENTRY]) / f"{ENTRY}.py").read_text()).items()}
out["complexity"] = cx
out["fits_dir"] = fits.name
json.dump(out, open(OUT, "w"), indent=1)
print("best_other", best_other, "best_grid", best_grid)
for t, v in out["entry_minus"].items():
    print(t[:45], "all", v["all"]["diff"], v["all"]["se"], "| noprod", v["no_production"]["diff"], v["no_production"]["se"],
          "| choice", v["choice_only"]["diff"], v["choice_only"]["se"])
print(json.dumps(cx))
