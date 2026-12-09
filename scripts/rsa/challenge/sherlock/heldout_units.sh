#!/bin/bash
set -euo pipefail
cd "$SCRATCH/auto-psych/refits_1203"
$SCRATCH/auto-psych/agent_trees/c849fb19dc228b3a/venv/bin/python - <<"PY"
import json, numpy as np, glob
b = [x for x in json.load(open("corpus_heldout.json"))["blocks"] if x["name"] == "pilot1_exp3"][0]
units = [t["unit"] for t in b["trials"]]
assert all(str(u).startswith("pilot1_exp3:") for u in units)
for f in glob.glob("heldout/*.transfer.npz"):
    z = np.load(f); assert list(z.keys()) == ["pilot1_exp3"] and len(z["pilot1_exp3"]) == len(units), f
json.dump({"block": "pilot1_exp3", "unit_per_trial": units}, open("heldout/pilot1_exp3_units.json", "w"))
print(len(units), "trials", len(set(units)), "units", sorted(set(units))[:3])
PY
