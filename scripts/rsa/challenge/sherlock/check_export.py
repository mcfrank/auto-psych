"""Checks on an export-scores folder (counts and aggregates only; never prints a unit name).
usage: check_export.py <corpus.json> <fits dir> <scores dir> <n expected theories or ->"""
import collections, gzip, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, "scripts/rsa/open_compute_checks")
import numpy as np
import rsa_grid
from src.rsa_open.loop.fitting import read_corpus

corpus, fits, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
blocks = read_corpus(corpus)
idx = json.load(gzip.open(out / "index.json.gz", "rt"))
names = sorted(p.stem for p in out.glob("*.npz"))
ok = True


def check(cond, msg):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + msg)


# The studies this export holds only as per-unit sums (sources without a licence when it was made). None since
# 2026-12-10, when Mayn & Demberg 2022 and 2023 were licensed CC-BY; before that, those two.
RESTRICTED = tuple(idx["restricted_studies"])
is_restricted = lambda s: bool(RESTRICTED) and s.startswith(RESTRICTED)
check(RESTRICTED == tuple(rsa_grid.RESTRICTED_STUDIES),
      f"the export's restricted studies {list(RESTRICTED)} are the code's {list(rsa_grid.RESTRICTED_STUDIES)}")
if sys.argv[4] != "-":
    check(len(names) == int(sys.argv[4]), f"{len(names)} theories exported, {sys.argv[4]} expected")
for b in blocks:
    e = idx["blocks"][b.name]
    per_trial = collections.Counter(e["trial_study"])
    restricted = collections.Counter(e["unit_sum_study"])
    print(f"{b.name}: {b.n} trials; per trial {dict(per_trial)}; unit sums (units) {dict(restricted)}")
    print("   raw sources in corpus:", dict(collections.Counter(rsa_grid.b_sources(b))))
    check(not any(is_restricted(s) for s in per_trial), f"{b.name}: no restricted study among the per-trial ones")
    raw = np.asarray(rsa_grid.b_sources(b), dtype=str)
    m = np.asarray([is_restricted(s) for s in raw], dtype=bool)
    check(len(e["trial_unit"]) == int((~m).sum()), f"{b.name}: per-trial rows = trials outside the restricted studies")
    check(bool(restricted) == bool(m.any()), f"{b.name}: unit sums exactly when it has restricted trials")
    if m.any():
        sizes = collections.Counter(np.asarray([str(u) for u in b.units])[m])
        check(set(restricted) <= set(RESTRICTED), f"{b.name}: every unit sum is of a restricted study")
        check(min(sizes.values()) >= 5, f"{b.name}: restricted units {len(sizes)}, trials per unit min {min(sizes.values())}, "
              f"median {int(np.median(list(sizes.values())))}")
    # anything that looks like a Prolific id (24 hex) or an MTurk worker id in a unit label
    labels = set(e["trial_unit"]) | set(e["unit_sum_names"])
    bad = [u for u in labels if re.search(r"(?<![0-9a-f])[0-9a-f]{24}(?![0-9a-f])", u) or re.search(r"\bA[0-9A-Z]{11,20}\b", u)]
    check(not bad, f"{b.name}: {len(labels)} distinct unit labels, {len(bad)} look like a participant id")
worst = 0.0
for n in names:
    raw, exp = dict(np.load(fits / f"{n}.npz")), dict(np.load(out / f"{n}.npz"))
    for b in blocks:
        a = float(raw[b.name].sum())
        c = float(exp[b.name].astype(np.float64).sum()) + float(exp.get(f"{b.name}__unit_sums", np.zeros(1)).astype(np.float64).sum())
        worst = max(worst, abs(a - c))
check(worst < 0.5, f"exported totals match the fits' totals (largest difference {worst:.4f} nats)")
print("ALL OK" if ok else "SOME CHECK FAILED")
sys.exit(0 if ok else 1)
