"""Aggregates of pilot1_exp3's slider answers against the literal listener's probability of the probed object."""
import json, sys
from collections import defaultdict
import numpy as np
doc = json.load(open(sys.argv[1]))
b = [x for x in doc["blocks"] if x["name"] == "pilot1_exp3"][0]
print("link", {k: v for k, v in b["link"].items()})
rows = []
for t in b["trials"]:
    s, r = t["scene"], t["response"]
    O = np.asarray(s["objects"]); n = len(O); u = s["utterance"]; p = r["probe"]
    if u is None:
        l0 = 1.0 / n
    else:
        true = O[:, u] == 1
        l0 = (1.0 / true.sum()) if true[p] else 0.0
    rows.append((n, u is not None, l0, r["value"]))
A = np.asarray(rows, dtype=float)
print("trials", len(A), "value range", A[:, 3].min(), A[:, 3].max(), "mean", A[:, 3].mean().round(1),
      "share at 0", (A[:, 3] == 0).mean().round(3), "share at max", (A[:, 3] == A[:, 3].max()).mean().round(3))
g = defaultdict(list)
for n, h, l0, v in rows:
    g[(int(n), bool(h), round(l0, 2))].append(v)
print("n_objects heard L0(probe): count, mean value, sd")
for k in sorted(g):
    v = np.asarray(g[k]); print("  ", k, len(v), v.mean().round(1), v.std().round(1))
h = A[A[:, 1] == 1]
print("heard trials: corr(value, L0) =", np.corrcoef(h[:, 3], h[:, 2])[0, 1].round(3), " n", len(h))
print("all trials: corr(value, L0) =", np.corrcoef(A[:, 3], A[:, 2])[0, 1].round(3))
