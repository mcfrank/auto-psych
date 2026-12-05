"""The challenge's variant log: every theory file tried, what it changed, its local score and its complexity.

    uv run python scripts/rsa/challenge/variant_log.py <corpus.json> <fits dir> <out dir>

Reads each variant's docstring, its per-trial local scores (`<fits dir>/<name>.npz`, written by `fastcv.py`) and its
complexity on active code, and writes `<out dir>/variant_scores.json` (per study) and `<out dir>/VARIANTS.md`.
Scores are differences in summed out-of-fold log probability from plain RSA (the grid's depth 1, no salience,
Boolean meanings), fitted with the same quick scorer on the same 22 local study columns.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
PLAIN = "grid_d1_nosal_bool_nocost"
LOCAL_RIVALS = {  # rivals refitted with the same quick scorer: name of the fit -> label
    "closed_c1e2_contrastive_extremity_noisy_speaker": "closed campaign's best (c1e2)",
    "cons_d2_dup_rich_emp_sur_red_asp_int_avo_comp_conf_bind_att": "consolidation superset",
    "cons_dup_sur_red_asp_int_comp_bind": "consolidation, after elimination",
    "fixed2_contrastive_anchor_decision_l2": "fixed chain, experiment 2",
    "fixed3_sole_exclusion_shadowing_heuristic": "fixed chain, experiment 3",
    "fixed1_prototype_tier_confusion_l2": "fixed chain, experiment 1",
    "closed_c2e3_competition_endpoint_binding_lapse_l2": "closed chain 2, experiment 3",
    "open3_complexity_gated_retrieval_decision_l2": "open chain, experiment 3",
    "grid_d1_lstsingleton_bool_nocost": "best grid theory",
}


def main(corpus: Path, fits: Path, out: Path) -> None:
    from fastcv import Scorer, families
    from src.rsa_open.complexity import measure

    sc = Scorer(corpus)
    load = lambda n: sc.my_unit_sums(dict(np.load(fits / f"{n}.npz")))
    plain = load(PLAIN)
    files = {p.stem: p for p in sorted((REPO / "data/rsa_open/challenge/variants").glob("*.py"))}
    files.update({p.stem: p for p in (REPO / "data/rsa_open/challenge/submission").glob("*.py")})
    files.update({n: REPO / "data/rsa_open/grid/discovered" / f"{n}.py" for n in LOCAL_RIVALS if "grid_" not in n})
    files["grid_d1_lstsingleton_bool_nocost"] = None
    rows = {}
    for name, path in files.items():
        if not (fits / f"{name}.npz").exists():
            print(f"[log] no local fit for {name}: left out")
            continue
        cmp = sc.compare(load(name), plain)
        fam = families([s for s in cmp if s != "pooled"])
        info = json.loads((fits / f"{name}.json").read_text()) if (fits / f"{name}.json").exists() else {}
        m = measure(path.read_text()) if path else {}
        rows[name] = {
            "what": (ast.get_docstring(ast.parse(path.read_text())) or "").split("\n\n")[0].replace("\n", " ") if path else "",
            "label": LOCAL_RIVALS.get(name, ""),
            "gain_over_plain_rsa": round(cmp["pooled"][0], 1), "se": round(cmp["pooled"][1], 1),
            "by_family": {k: round(sum(cmp[s][0] for s in ss), 1) for k, ss in fam.items()},
            "by_study": {s: round(v[0], 1) for s, v in cmp.items() if s != "pooled"},
            "n_params": m.get("n_params"), "halstead_volume": round(m["halstead_volume"]) if m else None,
            "lines": m.get("lines"), "hand_set_numbers": m.get("hand_set_numbers"),
            "start_spread": round(info["start_spread"], 1) if "start_spread" in info else None,
            "params": {k: round(v, 3) for k, v in info.get("params", {}).items() if "@" not in k},
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "variant_scores.json").write_text(json.dumps(rows, indent=1))
    order = lambda n: (0 if n.startswith("v") and n[1:3].isdigit() else 1 if n.startswith("challenge") else 2,
                       int("".join(c for c in n.split("_")[0][1:] if c.isdigit()) or 0) if n.startswith("v") else 0, n)
    lines = ["# Challenge: every variant tried", "",
             "Written by `scripts/rsa/challenge/variant_log.py` (the cloud session; not reviewed by a person). "
             "Gain: summed out-of-fold log probability over plain RSA, by the quick MAP cross-validation "
             "(`fastcv.py`) on the 22 study columns this repository may hold; SE: clustered by unit. "
             "Halstead volume and parameters are on active code (`src/rsa_open/complexity.py`). "
             "The official score is the Sherlock fit; these are estimates.", "",
             "| file | what it is | parameters | Halstead | gain | SE |", "|---|---|---:|---:|---:|---:|"]
    for name in sorted(rows, key=order):
        r = rows[name]
        what = r["label"] or r["what"]
        lines.append(f"| `{name[:48]}` | {what} | {r['n_params'] if r['n_params'] is not None else ''} | "
                     f"{r['halstead_volume'] or ''} | {r['gain_over_plain_rsa']:+.0f} | {r['se']:.0f} |")
    (out / "VARIANTS.md").write_text("\n".join(lines) + "\n")
    print(f"[log] {len(rows)} theories -> {out}/VARIANTS.md, variant_scores.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
