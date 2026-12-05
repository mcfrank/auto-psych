"""The submission against the official scores of other theories, per study: difference and unit-clustered SE.

    uv run python scripts/rsa/challenge/scoreboard.py <corpus.json> <scores.npz> <out.json> [--label "..."]

`<scores.npz>` holds a theory's out-of-fold log probability per trial on the local corpus (from `fastcv.py`, quick
MAP fits, or `nuts_cv.py`, the official procedure). The rivals' scores are the official ones
(`data/rsa_open/grid/all_studies/per_trial/`, NUTS on Sherlock), summed over the same units of the same 22 study
columns. Mayn & Demberg 2022 and 2023 are not in the local corpus, so they are in neither side of any difference.
Writes the table as JSON and prints it as markdown.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastcv import REFERENCE, Scorer, families  # noqa: E402

RIVALS = {
    REFERENCE: "plain RSA",
    "grid_d1_lstsingleton_bool_nocost": "best grid theory",
    "closed_c1e2_contrastive_extremity_noisy_speaker": "closed c1e2",
    "cons_d2_dup_rich_emp_sur_red_asp_int_avo_comp_conf_bind_att": "superset",
    "fixed2_contrastive_anchor_decision_l2": "fixed2",
    "fixed3_sole_exclusion_shadowing_heuristic": "fixed3",
    "open3_complexity_gated_retrieval_decision_l2": "open3",
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("scores", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    sc = Scorer(a.corpus)
    lpd = dict(np.load(a.scores))
    missing = {k: int(np.isnan(v).sum()) for k, v in lpd.items() if np.isnan(v).any()}
    if missing:
        raise ValueError(f"trials without a score (an unfinished cross-validation?): {missing}")
    mine = sc.my_unit_sums(lpd)
    n_trials = {}
    for b in sc.blocks:
        for s in sc.studies[b.name]:
            n_trials[s] = n_trials.get(s, 0) + 1
    cmp = {r: sc.compare(mine, sc.official_unit_sums(r)) for r in RIVALS}
    studies = [s for s in cmp[REFERENCE] if s != "pooled"]
    fam = families(studies)
    table = {"label": a.label, "scores": str(a.scores.name), "n_trials": n_trials, "rivals": RIVALS,
             "by_study": {r: {s: [round(v[0], 1), round(v[1], 1)] for s, v in c.items()} for r, c in cmp.items()},
             "by_family": {r: {k: round(sum(c[s][0] for s in ss), 1) for k, ss in fam.items()} for r, c in cmp.items()}}
    a.out.write_text(json.dumps(table, indent=1))
    cell = lambda v: f"{v[0]:+.0f} ({v[0] / max(v[1], 1e-9):+.1f})"
    print(f"Submission minus each theory's official score ({a.label or a.scores.name}); in brackets, the difference in "
          "unit-clustered SEs.\n")
    print("| study | trials | " + " | ".join(RIVALS.values()) + " |")
    print("|---|---:|" + "---:|" * len(RIVALS))
    for s in studies:
        print(f"| {s} | {n_trials[s]} | " + " | ".join(cell(cmp[r][s]) for r in RIVALS) + " |")
    print(f"| **all 22** | {sum(n_trials.values())} | " + " | ".join(f"**{cell(cmp[r]['pooled'])}**" for r in RIVALS) + " |")


if __name__ == "__main__":
    main()
