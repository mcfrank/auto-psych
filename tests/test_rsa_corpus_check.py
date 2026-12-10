"""The check a corpus file passes before it is committed or shared (scripts/rsa/challenge/sherlock/check_corpus.py).

A corpus holds every study's trials. Before one goes into a public repository it must be the file the fits read
(the archive manifest's md5), in the order the committed score exports follow, and hold nothing but displays,
numeric responses and unit labels: no participant id, no free text.
"""

import csv
import dataclasses
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path("scripts/rsa/challenge/sherlock/check_corpus.py")


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("check_corpus", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _corpus(tmp_path, sources=("lit_a", "lit_a", "lit_b", "lit_b", "lit_b", "lit_a")):
    from src.rsa.context import Context
    from src.rsa_open.corpus import Block
    from src.rsa_open.links import likelihood
    from src.rsa_open.loop.fitting import write_corpus

    contexts = tuple(Context(objects=((1, 0), (0, 1), (1, 1)), feature_names=("hat", "glasses"), utterance=i % 2,
                             item=f"item{i}") for i in range(6))
    units = ("a", "b", "m1", "m1", "m2", "c")
    block = Block("E", likelihood("choice"), contexts, tuple({"choice": i % 3} for i in range(6)), units, sources, ())
    return write_corpus(tmp_path / "corpus.json", [block])


def _manifest(tmp_path, corpus, **changes):
    row = {"table": "corpus", "file_name": corpus.name, "bytes": corpus.stat().st_size,
           "md5_hex": hashlib.md5(corpus.read_bytes()).hexdigest(), **changes}
    path = tmp_path / "manifest.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerows([{**row, "table": "fits", "file_name": "t.npz"}, row])
    return path


def _index(tmp_path, restricted, **changes):
    """An export-scores index for `_corpus`, as rsa_grid.export_scores writes it."""
    units, sources = ("a", "b", "m1", "m1", "m2", "c"), ("lit_a", "lit_a", "lit_b", "lit_b", "lit_b", "lit_a")
    keep = [s not in restricted for s in sources]
    block = {"n_trials": 6, "trial_study": [s for s, k in zip(sources, keep) if k],
             "trial_unit": [u for u, k in zip(units, keep) if k],
             "unit_sum_names": sorted({u for u, k in zip(units, keep) if not k}), **changes}
    out = tmp_path / "per_trial"
    out.mkdir(exist_ok=True)
    with gzip.open(out / "index.json.gz", "wt") as f:
        json.dump({"restricted_studies": list(restricted), "blocks": {"E": block}}, f)
    return out


def test_the_scene_fields_are_the_displays(check):
    from src.rsa.context import Context

    assert check.SCENE_KEYS == {f.name for f in dataclasses.fields(Context)}


def test_a_sound_corpus_passes_against_its_manifest_and_both_kinds_of_index(check, tmp_path):
    corpus = _corpus(tmp_path)
    assert check.manifest_problems(corpus, _manifest(tmp_path, corpus)) == []
    doc = json.loads(corpus.read_text())
    assert check.content_problems(doc) == []
    assert check.index_problems(doc, _index(tmp_path, ())) == []
    assert check.index_problems(doc, _index(tmp_path, ("lit_b",))) == []  # an export made while lit_b had no licence
    assert check.main([str(corpus), str(_manifest(tmp_path, corpus)), str(_index(tmp_path, ()))]) == 0


def test_another_file_than_the_archived_one_fails(check, tmp_path):
    corpus = _corpus(tmp_path)
    assert any("md5" in p for p in check.manifest_problems(corpus, _manifest(tmp_path, corpus, md5_hex="0" * 32)))
    assert any("bytes" in p for p in check.manifest_problems(corpus, _manifest(tmp_path, corpus, bytes=1)))
    assert check.main([str(corpus), str(_manifest(tmp_path, corpus, md5_hex="0" * 32))]) == 1


@pytest.mark.parametrize("unit", ["5f1c2d3e4a5b6c7d8e9f0a1b", "A1B2C3D4E5F6G7", "someone@example.org"])
def test_a_label_that_looks_like_a_participant_fails_without_being_printed(check, tmp_path, capsys, unit):
    doc = json.loads(_corpus(tmp_path).read_text())
    doc["blocks"][0]["trials"][2]["unit"] = unit
    problems = check.content_problems(doc)
    assert len(problems) == 1 and unit not in problems[0]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(doc))
    assert check.main([str(path), "-"]) == 1
    assert unit not in capsys.readouterr().out


def test_free_text_or_an_extra_field_fails(check, tmp_path):
    doc = json.loads(_corpus(tmp_path).read_text())
    doc["blocks"][0]["trials"][0]["response"]["comment"] = "I guessed"
    assert any("response" in p for p in check.content_problems(doc))
    doc = json.loads((tmp_path / "corpus.json").read_text())
    doc["blocks"][0]["trials"][0]["participant"] = 7
    assert any("participant" in p for p in check.content_problems(doc))
    doc = json.loads((tmp_path / "corpus.json").read_text())
    doc["blocks"][0]["trials"][0]["scene"]["note"] = "x"
    assert any("scene" in p for p in check.content_problems(doc))


def test_a_corpus_in_another_order_than_the_scores_fails(check, tmp_path):
    doc = json.loads(_corpus(tmp_path).read_text())
    trials = doc["blocks"][0]["trials"]
    trials[0], trials[1] = trials[1], trials[0]
    assert any("order" in p for p in check.index_problems(doc, _index(tmp_path, ())))
    assert any("trials" in p for p in check.index_problems(json.loads((tmp_path / "corpus.json").read_text()),
                                                           _index(tmp_path, (), n_trials=7)))
