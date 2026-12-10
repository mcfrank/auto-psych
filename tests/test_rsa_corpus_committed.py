"""The committed corpus (data/rsa_open/grid/corpus/corpus_drop2.json) is the one the clean refit's fits read.

It was committed on 2026-12-10, when every literature source had a licence. The Redivis manifest holds the md5 of
the file the fits read; the per-trial score exports are in its order. A corpus edited, rebuilt or replaced would
silently detach every committed score from its trial.
"""

import importlib.util
import json
from pathlib import Path

import pytest

GRID = Path("data/rsa_open/grid")
CORPUS = GRID / "corpus" / "corpus_drop2.json"
BLOCKS = {"E": 50587, "closed": 35971, "pilot1_exp1": 2952, "pilot1_exp2": 4530, "s1_open_exp1": 4750,
          "s1_open_exp2": 3925, "s1_open_exp3": 6840, "s1_fixed": 13598}


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("check_corpus", "scripts/rsa/challenge/sherlock/check_corpus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def doc():
    return json.loads(CORPUS.read_text())


def test_it_is_the_archived_file(check):
    assert check.manifest_problems(CORPUS, GRID / "all_studies_clean" / "redivis_manifest.csv") == []


def test_it_holds_the_eight_blocks_and_nothing_about_participants(check, doc):
    assert {b["name"]: len(b["trials"]) for b in doc["blocks"]} == BLOCKS
    assert check.content_problems(doc) == []


@pytest.mark.parametrize("export", ["all_studies_clean", "all_studies"])
def test_the_committed_scores_are_in_its_order(check, doc, export):
    """Every study at trial level since 2026-12-10 (no study held back as per-unit sums)."""
    index = GRID / export / "per_trial"
    assert check.index_problems(doc, index) == []
    import gzip

    whole = json.load(gzip.open(index / "index.json.gz", "rt"))
    assert whole["restricted_studies"] == []
    assert {name: len(b["trial_unit"]) for name, b in whole["blocks"].items()} == BLOCKS
