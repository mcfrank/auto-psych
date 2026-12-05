"""Leave-one-block-out scores (`transfer.py`) as a table: each theory's gain over plain RSA per block, and the
submission's difference from each theory with the unit-clustered SE.

    uv run python scripts/rsa/challenge/transfer_table.py <corpus.json> <transfer dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastcv import REFERENCE, Scorer  # noqa: E402

ENTRY = "challenge_similar_crowd_noisy_speaker"
corpus, folder, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sc = Scorer(corpus)
names = sorted(p.name[:-len(".transfer.npz")] for p in folder.glob("*.transfer.npz"))
lpd = {n: dict(np.load(folder / f"{n}.transfer.npz")) for n in names}
blocks = [b.name for b in sc.blocks]


def unit_diffs(a, b, block):  # per unit of the block: summed difference
    sums = {}
    for u, d in zip(sc.units[block], lpd[a][block] - lpd[b][block]):
        sums[u] = sums.get(u, 0.0) + float(d)
    return np.asarray(list(sums.values()))


table = {"gain_over_plain_rsa": {}, "entry_minus": {}}
for n in names:
    table["gain_over_plain_rsa"][n] = {b: round(float(lpd[n][b].sum() - lpd[REFERENCE][b].sum()), 1) for b in blocks}
    table["gain_over_plain_rsa"][n]["all"] = round(sum(table["gain_over_plain_rsa"][n].values()), 1)
    if n != ENTRY:
        row, var = {}, 0.0
        for b in blocks:
            d = unit_diffs(ENTRY, n, b)
            se = float(np.sqrt(len(d) * np.var(d)))
            row[b] = [round(float(d.sum()), 1), round(se, 1)]
            var += se ** 2
        row["all"] = [round(sum(v[0] for v in row.values()), 1), round(float(np.sqrt(var)), 1)]
        table["entry_minus"][n] = row
out.write_text(json.dumps(table, indent=1))
order = sorted(names, key=lambda n: -table["gain_over_plain_rsa"][n]["all"])
print("Gain over plain RSA when the block is left out of the theory's fit:\n")
print("| theory | " + " | ".join(blocks) + " | all |")
print("|---|" + "---:|" * (len(blocks) + 1))
for n in order:
    g = table["gain_over_plain_rsa"][n]
    print(f"| `{n[:40]}` | " + " | ".join(f"{g[b]:+.0f}" for b in blocks) + f" | **{g['all']:+.0f}** |")
print("\nThe entry minus each theory (difference in unit-clustered SEs in brackets):\n")
print("| theory | " + " | ".join(blocks) + " | all |")
print("|---|" + "---:|" * (len(blocks) + 1))
for n in order:
    if n == ENTRY:
        continue
    r = table["entry_minus"][n]
    print(f"| `{n[:40]}` | " + " | ".join(f"{r[b][0]:+.0f} ({r[b][0] / max(r[b][1], 1e-9):+.1f})" for b in blocks + ["all"]) + " |")
