"""Checks on a corpus file before it is committed or shared. Prints counts and field names only: never a unit, an
item or a matched string.

usage: check_corpus.py <corpus.json> <redivis_manifest.csv or -> [<export-scores folder> ...]

1. With a manifest: the file's md5 and size are the manifest's row for that file name, so it is the archived file,
   the one the fits read.
2. Content: format 1; every trial is {scene, response, unit, source}; a scene has only a display's fields; a
   response holds only numbers (no free text); no string anywhere looks like a Prolific id, an MTurk worker id or
   an e-mail address.
3. For each export-scores folder (`per_trial/`): its index describes this corpus in this order (the blocks, their
   trial counts, each per-trial unit in order, and the units of any study that export held back as sums).

Written by Claude (cloud session); not reviewed by a person. Needs only the standard library.
"""

import collections
import csv
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

CORPUS_FORMAT = 1  # src/rsa_open/loop/fitting.py
BLOCK_KEYS = {"name", "link", "trials", "fixed"}
TRIAL_KEYS = {"scene", "response", "unit", "source"}
# The fields of src.rsa.context.Context (a test holds the two equal): one trial's display, nothing about who saw it.
SCENE_KEYS = {"objects", "feature_names", "utterance", "item", "familiarization", "grayscale", "valence", "messages"}
ID_PATTERNS = {
    "a Prolific id (24 hexadecimal characters)": re.compile(r"(?<![0-9a-f])[0-9a-f]{24}(?![0-9a-f])"),
    "an MTurk worker id": re.compile(r"\bA[0-9A-Z]{11,20}\b"),
    "an e-mail address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
}


def manifest_problems(path, manifest):
    path = Path(path)
    rows = [r for r in csv.DictReader(open(manifest)) if r["table"] == "corpus" and r["file_name"] == path.name]
    if len(rows) != 1:
        return [f"the manifest has {len(rows)} corpus rows named {path.name}, not 1"]
    (row,) = rows
    problems = []
    if path.stat().st_size != int(row["bytes"]):
        problems.append(f"{path.stat().st_size} bytes, the manifest has {row['bytes']} bytes")
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    if md5 != row["md5_hex"]:
        problems.append(f"md5 {md5}, the manifest has md5 {row['md5_hex']}")
    return problems


def _text_fields(value, where):
    """The dotted names of every leaf of `value` that is not a number (or null)."""
    if isinstance(value, dict):
        return [f for k, v in value.items() for f in _text_fields(v, f"{where}.{k}")]
    if isinstance(value, list):
        return [f for v in value for f in _text_fields(v, where)]
    return [] if value is None or isinstance(value, (int, float)) else [where]


def _strings(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)
    elif isinstance(value, str):
        yield value


def content_problems(doc):
    problems = []
    if doc.get("format") != CORPUS_FORMAT:
        problems.append(f"corpus format {doc.get('format')!r}, not {CORPUS_FORMAT}")
    strings = set()
    for b in doc["blocks"]:
        name = b.get("name")
        if not {"name", "link", "trials"} <= set(b) <= BLOCK_KEYS:
            problems.append(f"block {name}: fields {sorted(b)}, not name, link, trials (and fixed)")
        other_trial, other_scene, text = collections.Counter(), collections.Counter(), collections.Counter()
        labels = 0
        for t in b["trials"]:
            other_trial.update(set(t) ^ TRIAL_KEYS)
            other_scene.update(set(t.get("scene", {})) - SCENE_KEYS)
            text.update(_text_fields(t.get("response"), "response"))
            labels += not isinstance(t.get("unit"), str) or not isinstance(t.get("source"), (str, type(None)))
            strings.update(_strings(t))
        if other_trial:
            problems.append(f"block {name}: trials are not exactly scene, response, unit, source: "
                            f"{dict(sorted(other_trial.items()))} (field: trials missing it or having it extra)")
        if other_scene:
            problems.append(f"block {name}: a scene holds more than a display: {dict(sorted(other_scene.items()))}")
        if text:
            problems.append(f"block {name}: a response holds something other than numbers: {dict(sorted(text.items()))}")
        if labels:
            problems.append(f"block {name}: {labels} trials whose unit is not text or whose source is not text or null")
    for kind, pattern in ID_PATTERNS.items():
        n = sum(bool(pattern.search(s)) for s in strings)
        if n:
            problems.append(f"{n} distinct strings look like {kind} (not printed)")
    return problems


def index_problems(doc, export_dir):
    idx = json.load(gzip.open(Path(export_dir) / "index.json.gz", "rt"))
    held_back = tuple(idx["restricted_studies"])  # studies that export kept only as per-unit sums
    names = [b["name"] for b in doc["blocks"]]
    if names != list(idx["blocks"]):
        return [f"blocks {names}, the index has {list(idx['blocks'])}"]
    problems = []
    for b in doc["blocks"]:
        e, trials = idx["blocks"][b["name"]], b["trials"]
        if len(trials) != e["n_trials"]:
            problems.append(f"{b['name']}: {len(trials)} trials, the index has {e['n_trials']}")
            continue
        sources = [t["source"] if t["source"] is not None else b["name"] for t in trials]
        summed = [bool(held_back) and s.startswith(held_back) for s in sources]
        units = [str(t["unit"]) for t, h in zip(trials, summed) if not h]
        if units != e["trial_unit"]:
            first = next((i for i, (u, v) in enumerate(zip(units, e["trial_unit"])) if u != v), min(len(units), len(e["trial_unit"])))
            problems.append(f"{b['name']}: the per-trial units are not in the index's order "
                            f"({len(units)} here, {len(e['trial_unit'])} there, first difference at {first})")
        if sorted({str(t["unit"]) for t, h in zip(trials, summed) if h}) != e["unit_sum_names"]:
            problems.append(f"{b['name']}: the units of the studies the index holds as sums differ")
    return problems


def main(argv):
    corpus, manifest, *exports = argv
    corpus = Path(corpus)
    print(f"{corpus.name}: {corpus.stat().st_size} bytes, md5 {hashlib.md5(corpus.read_bytes()).hexdigest()}")
    doc = json.loads(corpus.read_text())
    for b in doc["blocks"]:
        trials = b["trials"]
        studies = collections.Counter(t.get("source") or b.get("name") for t in trials)
        fields = sorted({k for t in trials for k in (t.get("response") or {})})
        print(f"  {b.get('name')}: {len(trials)} trials, {len({t.get('unit') for t in trials})} units, "
              f"response fields {fields}, studies {dict(sorted(studies.items()))}")
    print(f"  total {sum(len(b['trials']) for b in doc['blocks'])} trials in {len(doc['blocks'])} blocks")
    checks = [("content: displays, numeric responses and unit labels only; nothing like a participant id",
               content_problems(doc))]
    if manifest != "-":
        checks.insert(0, (f"the file is the one in {Path(manifest).name}", manifest_problems(corpus, manifest)))
    checks += [(f"{d}: its index is this corpus, in this order", index_problems(doc, d)) for d in exports]
    for what, problems in checks:
        print(("ok   " if not problems else "FAIL ") + what)
        for p in problems:
            print("       " + p)
    ok = not any(problems for _, problems in checks)
    print("ALL OK" if ok else "SOME CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
