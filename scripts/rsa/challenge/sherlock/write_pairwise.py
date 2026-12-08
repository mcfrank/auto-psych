"""The entry's pairwise differences, with unit-clustered SEs, from clean_analysis.json (written on Sherlock by
clean_analysis.py) to a small JSON beside the clean refit. Aggregates only: study sums, never trials.
usage: python write_pairwise.py <clean_analysis.json or counted_analysis.json> <out.json> [<theory>=<seed> ...]"""
import json, sys

src, out = sys.argv[1], sys.argv[2]
d = json.load(open(src))
d["seeds"] = {k: int(v) for k, v in (x.split("=") for x in sys.argv[3:])}
ENTRY = "challenge_similar_crowd_noisy_speaker"
doc = {
    "entry": ENTRY,
    "what": "entry minus each theory, summed out-of-fold log predictive density (nats) on the clean refit "
            "(fix B corpus, grouped 5-fold CV, 4 chains x 1,000 + 1,000); sampler seed 0, except theories whose "
            "seed-1 refit converged, which count at seed 1 (the second-seed rule, CHALLENGE_SCORING_REPORT.md)",
    "fits_dir": d.get("fits_dir", "fits_clean"),
    "seed": {t: d["seeds"].get(t, 0) for t in d["entry_minus"]} if "seeds" in d else None,
    "se": "per study: unit-clustered SE of the per-trial differences (src.models.clustered_se.cluster_dse); "
          "pooled rows combine studies as independent (square root of the summed variances)",
    "subsets": {"all": "all 24 study columns", "no_production": "without block s1_open_exp3",
                "choice_only": "blocks E, closed and s1_fixed"},
    "converged": {t: d["convergence"][t]["converged"] for t in d["entry_minus"]},
    "pooled_over_plain_rsa": {t: d["pooled"][t] for t in [ENTRY] + list(d["entry_minus"])},
    "best_other": d["best_other"], "best_grid": d["best_grid"],
    "entry_minus": d["entry_minus"],
}
json.dump(doc, open(out, "w"), indent=1)
print("wrote", out, "theories:", list(d["entry_minus"]))
