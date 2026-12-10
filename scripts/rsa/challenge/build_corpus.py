"""The challenge's local corpus: every study of the all-studies grid corpus that this repository may hold.

    uv run python scripts/rsa/challenge/build_corpus.py <out dir>

Built from the committed literature (pragmods, Sikos et al. 2021, Mayn & Demberg 2026) and the de-identified live
trials (`data/rsa_shared/`), in the official corpus's block layout (`data/rsa_open/grid/all_studies/per_trial/`):
E, closed, pilot1_exp1, pilot1_exp2, s1_open_exp1..3, s1_fixed. Mayn & Demberg 2022 and 2023 (no licence at the time
of the challenge; CC-BY and committed since 2026-12-10) are not in it: 100,515 of the official 123,153 trials. **Open pilot 1's experiment 3 is never read** (the challenge's
untouched held-out set).

Then checks the result against the official index: every block's trial count, and each study's multiset of units.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/rsa/open_compute_checks"))
import src.rsa_open  # noqa: E402,F401

SHARED = REPO / "data/rsa_shared"
LIT = REPO / "src/pipelines/outer_loop/projects/rsa_reference/data"
INDEX = REPO / "data/rsa_open/grid/all_studies/per_trial/index.json.gz"
OPEN = {  # prefix -> (shared study, experiments, run tree with the frozen paradigms, merge)
    "pilot1": ("open_pilot1", (1, 2), REPO / "data/rsa_open/live/open_chain_0", False),  # never experiment 3
    "s1_open": ("s1_open", (1, 2, 3), REPO / "data/rsa_open/live_v2/open_chain_0", False),
    "s1_fixed": ("s1_fixed", (1, 2, 3), REPO / "data/rsa_open/live_v2/fixed_chain_0", True),
}
CLOSED = {**{f"c{c}e{e}": (f"closed_c{c}", e, f"outer_e{e}") for c in range(3) for e in (1, 2, 3)},
          "final": ("closed_final", 1, "run_e1")}
DESIGN_FIELDS = ("probe", "target", "utterance", "second_probe", "second_target", "second_utterance")


def kept_people() -> set:
    return {(r["study"], r["experiment"], r["person"]) for r in csv.DictReader(open(SHARED / "people.csv"))
            if r["kept"] == "True"}


def compact(value: str) -> str:
    return json.dumps(json.loads(value), separators=(",", ":"))


def closed_csv(study: str, experiment: int, label: str, out: Path, kept: set) -> Path:
    """One closed experiment's modelled trials in the literature's schema (`src.rsa.dataset`)."""
    fields = ["source", "participant_id", "experiment", "condition", "item", "feature_names", "objects", "query",
              "utterance", "framing", "familiarization", "grayscale", "dv", "choice", "included", "messages"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in csv.DictReader(open(SHARED / "trials" / f"{study}.csv")):
            if r["experiment"] != f"experiment{experiment}" or r["phase"] != "test" or r["task"] != "rsa_choice":
                continue
            if r["condition"] == "catch" or (study, r["experiment"], r["person"]) not in kept:
                continue
            n_feat = len(json.loads(r["feature_names"]))
            w.writerow({"source": "auto_psych", "participant_id": r["person"], "experiment": label,
                        "condition": r["condition"], "item": r["item"], "feature_names": compact(r["feature_names"]),
                        "objects": compact(r["objects"]), "query": r["query"], "utterance": r["utterance"],
                        "framing": "one_word", "familiarization": "", "grayscale": "", "dv": "forced_choice",
                        "choice": r["choice"], "included": "True",
                        "messages": compact(r["messages"]) if r["messages"] else json.dumps(list(range(n_feat)), separators=(",", ":"))})
    return out


def open_rows(study: str, experiment: int, kept: set) -> list:
    """An open-campaign experiment's kept people's trial rows, as `src.rsa_open.live.person` wrote them."""
    if study == "open_pilot1" and experiment == 3:
        raise ValueError("open pilot 1's experiment 3 is the challenge's held-out set: not read")
    rows = []
    for r in csv.DictReader(open(SHARED / "trials" / f"{study}.csv")):
        if r["experiment"] != f"experiment{experiment}" or r["task"] != "rsa_open_trial":
            continue
        if (study, r["experiment"], r["person"]) not in kept:
            continue
        rows.append({"participant": r["person"], "phase": r["phase"], "unit": int(r["unit"]) if r["unit"] else None,
                     "objects": json.loads(r["objects"]), "heard": int(r["heard"]) if r["heard"] != "" else None,
                     **{k: int(r[k]) for k in DESIGN_FIELDS if r.get(k, "") != ""},
                     "response": json.loads(r["response"])})
    return rows


def build(out: Path) -> Path:
    from rsa_grid import build_corpus
    from src.rsa_open.corpus import paradigm_block
    from src.rsa_open.loop.fitting import write_corpus
    from src.rsa_open.paradigm import load_paradigm

    out.mkdir(parents=True, exist_ok=True)
    kept = kept_people()
    spec = {"literature": [str(LIT / f) for f in ("pragmods_trials.csv", "mayn_demberg_2026_trials.csv",
                                                  "sikos_2021_trials.csv")],
            "closed": {}, "corpora": []}
    for label, (study, e, exp_label) in CLOSED.items():
        spec["closed"][label] = str(closed_csv(study, e, exp_label, out / f"closed_{label}.csv", kept))
    for prefix, (study, experiments, tree, merge) in OPEN.items():
        blocks = []
        for e in experiments:
            paradigm = load_paradigm(tree / f"experiment{e}/design/frozen/paradigm.json")
            blocks.append(paradigm_block(f"exp{e}", paradigm, open_rows(study, e, kept)))
        path = out / f"{prefix}_corpus.json"
        write_corpus(path, blocks)
        spec["corpora"].append({"path": str(path), "prefix": prefix, **({"merge": True} if merge else {})})
    (out / "studies.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return build_corpus(out / "studies.yaml", out / "corpus.json")


def check(corpus: Path) -> None:
    """Against the official index: each block's shareable trials, and each study's units with their trial counts."""
    from rsa_grid import study_labels
    from src.rsa_open.loop.fitting import read_corpus

    index = json.load(gzip.open(INDEX, "rt"))["blocks"]
    blocks = {b.name: b for b in read_corpus(corpus)}
    if set(blocks) != set(index):
        raise ValueError(f"blocks differ: mine {sorted(blocks)}, official {sorted(index)}")
    import re

    def norm(u):  # the study label before ':' differs (pragmods / pragmods_trials); so does 3 / 3.0 for the word
        u = re.sub(r"\|utterance\|(\d+)(\||$)", r"|utterance|\1.0\2", u.split(":", 1)[1])
        return u[:-4] if u.endswith("|nan") else u  # the official one-file literature has an empty messages column
    for name, b in blocks.items():
        official = index[name]
        if b.n != len(official["trial_unit"]):
            raise ValueError(f"{name}: {b.n} trials, official {len(official['trial_unit'])}")
        mine = defaultdict(Counter)
        for s, u in zip(study_labels(b), b.units):
            mine[s][norm(u)] += 1
        theirs = defaultdict(Counter)
        for s, u in zip(official["trial_study"], official["trial_unit"]):
            theirs[s][norm(u)] += 1
        for s in sorted(set(mine) | set(theirs)):
            if mine[s] != theirs[s]:
                only_m = list((mine[s] - theirs[s]).items())[:3]
                only_t = list((theirs[s] - mine[s]).items())[:3]
                raise ValueError(f"{name}/{s}: units differ. Only mine: {only_m}; only official: {only_t}")
        same_order = [norm(u) for u in b.units] == [norm(u) for u in official["trial_unit"]]
        print(f"[check] {name}: {b.n} trials, {sum(len(c) for c in mine.values())} units match"
              f"{'' if same_order else ' (trial order differs)'}")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    check(out / "corpus.json" if "--check-only" in sys.argv else build(out))
