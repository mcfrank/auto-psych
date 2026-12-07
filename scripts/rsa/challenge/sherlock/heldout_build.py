"""HANDOFF_challenge_scoring.md C4.1: the clean refit's corpus plus open pilot 1's experiment 3 as `pilot1_exp3`.
usage: heldout_build.py <base corpus> <frozen paradigm.json> <out corpus>   (run from the repo root)
Built as scripts/rsa/challenge/build_corpus.py builds the other open experiments (paradigm_block on the kept
people's rows from data/rsa_shared), named as rsa_grid.build_corpus names a prefixed block. Prints counts only."""
import csv, json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from src.rsa_open.corpus import Block, assign_folds, paradigm_block
from src.rsa_open.loop.fitting import read_corpus, write_corpus
from src.rsa_open.paradigm import load_paradigm

base, paradigm_path, out = map(Path, sys.argv[1:4])
SHARED = Path("data/rsa_shared")
DESIGN_FIELDS = ("probe", "target", "utterance", "second_probe", "second_target", "second_utterance")
STUDY, EXP = "open_pilot1", "experiment3"
people = list(csv.DictReader(open(SHARED / "people.csv")))
kept = {r["person"] for r in people if r["study"] == STUDY and r["experiment"] == EXP and r["kept"] == "True"}
print(f"{STUDY} {EXP}: {sum(r['study'] == STUDY and r['experiment'] == EXP for r in people)} people, {len(kept)} kept")
rows = []
for r in csv.DictReader(open(SHARED / "trials" / f"{STUDY}.csv")):
    if r["experiment"] != EXP or r["task"] != "rsa_open_trial" or r["person"] not in kept:
        continue
    rows.append({"participant": r["person"], "phase": r["phase"], "unit": int(r["unit"]) if r["unit"] else None,
                 "objects": json.loads(r["objects"]), "heard": int(r["heard"]) if r["heard"] != "" else None,
                 **{k: int(r[k]) for k in DESIGN_FIELDS if r.get(k, "") != ""},
                 "response": json.loads(r["response"])})
print("rows by phase:", dict(Counter(r["phase"] for r in rows)))
b = paradigm_block("exp3", load_paradigm(paradigm_path), rows)
name = "pilot1_exp3"
new = Block(name, b.link, b.contexts, b.responses, tuple(f"{name}:{u}" for u in b.units), tuple(name for _ in b.units), b.fixed)
blocks = read_corpus(base)
assert name not in [x.name for x in blocks]
print(f"{name}: {new.n} trials, {len(set(new.units))} units, link {new.link.name}, "
      f"response keys {sorted(Counter(k for r in new.responses for k in r))}, folds {dict(Counter(assign_folds(new, 5, seed=0).tolist()))}")
write_corpus(out, blocks + [new])
again = read_corpus(out)
assert [x.name for x in again] == [x.name for x in blocks] + [name]
for x, y in zip(blocks, again):
    assert x.responses == y.responses and x.units == y.units, x.name
print(f"wrote {out}: {len(again)} blocks; the base corpus's blocks unchanged")
