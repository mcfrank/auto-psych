"""C4.3: each theory's summed score on pilot1_exp3 and the entry's difference from each, unit-clustered SE
(as fastcv.Scorer.compare: sqrt(n_units * var(per-unit differences)))."""
import glob, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
corpus, d = Path(sys.argv[1]), Path(sys.argv[2])
b = [x for x in json.load(open(corpus))["blocks"] if x["name"] == "pilot1_exp3"][0]
units = np.asarray([t["unit"] for t in b["trials"]])
Z = {Path(f).name.split(".")[0]: np.load(f)["pilot1_exp3"] for f in sorted(glob.glob(str(d / "*.transfer.npz")))}
entry = "challenge_similar_crowd_noisy_speaker"
def unit_sums(v): return np.asarray([v[units == u].sum() for u in np.unique(units)])
out = {"n_trials": int(len(units)), "n_units": int(len(np.unique(units))), "theories": {}}
print(f"pilot1_exp3: {len(units)} trials, {len(np.unique(units))} units")
for k, v in sorted(Z.items(), key=lambda kv: -kv[1].sum()):
    assert len(v) == len(units) and np.isfinite(v).all(), k
    dd = unit_sums(Z[entry] - v)
    se = float(np.sqrt(len(dd) * np.var(dd)))
    out["theories"][k] = {"total": float(v.sum()), "entry_minus": float(dd.sum()), "se": se,
                          "units_entry_ahead": int((dd > 0).sum())}
    print(f"{k[:46]:47s} {v.sum():10.1f}   entry - this {dd.sum():+8.1f}  SE {se:6.1f}  "
          f"({'' if se == 0 else f'{dd.sum() / se:+.1f} SE'}; entry ahead on {(dd > 0).sum()} of {len(dd)} units)")
(d / "heldout_compare.json").write_text(json.dumps(out, indent=1))
