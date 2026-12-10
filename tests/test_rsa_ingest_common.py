"""The external-dataset ingest's shared machinery: pins, the column contract, combining.

These run in CI: they read only committed files (pragmods and the CC-BY
sources) and write only to temporary directories.

Every source is CC-BY and committed since 2026-12-10, when the two GitHub
repositories of Mayn & Demberg (2022, 2023) stated a licence. The rule that a
source without a redistribution licence commits only its pin file stays, and
is tested for any such source added later.
"""

from __future__ import annotations

import dataclasses
import json
import re
import hashlib

import pandas as pd
import pytest

from src.rsa import pragmods_ingest
from src.rsa.dataset import DEFAULT_TRIALS_CSV, load_forced_choice
from src.rsa.ingest import combine as combine_mod
from src.rsa.ingest.common import COLUMNS, check_frame
from src.rsa.ingest.fetch import PinMismatch, SourceFile, fetch
from src.rsa.ingest.mayn_demberg import MAYN_DEMBERG_2022, MAYN_DEMBERG_2023, MAYN_DEMBERG_2026, derive_roles
from src.rsa.ingest.run import NOT_INGESTED, SOURCES
from src.rsa.ingest.sikos2021 import SIKOS_2021
from tests.paths import REPO_ROOT

COMMITTED = tuple(s for s in SOURCES.values() if s.commit_csv)

# The CSVs every campaign fit read, hashed while these two sources had no licence and were built only in the
# gitignored cache (their pin files up to commit dd9252e7). Committing them must not change a byte.
FITTED_SHA256 = {
    "mayn_demberg_2022": "67ec3f8b1b56e8771bca0116291b2e69ed9422746e5a80736164e01f7310b365",
    "mayn_demberg_2023": "5a596790694b5f4b3693266d10b079c91e564f4efc7cd45aa9171d2abbdf586d",
}


def test_the_contract_is_the_pragmods_columns_plus_source_messages_covariates():
    assert COLUMNS == ["source", *pragmods_ingest.COLUMNS, "messages", "covariates"]


def test_a_cached_file_with_the_wrong_hash_raises_and_is_not_replaced(tmp_path):
    pinned = SourceFile("x.csv", "https://example.invalid/x.csv", hashlib.sha256(b"right").hexdigest(), 5)
    path = tmp_path / "src" / "raw" / "x.csv"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"wrong")
    with pytest.raises(PinMismatch, match="delete"):
        fetch(pinned, tmp_path, "src", offline=True)
    assert path.read_bytes() == b"wrong"


def test_a_missing_file_offline_raises(tmp_path):
    pinned = SourceFile("x.csv", "https://example.invalid/x.csv", "0" * 64, 1)
    with pytest.raises(FileNotFoundError, match="offline"):
        fetch(pinned, tmp_path, "src", offline=True)


def test_a_correctly_cached_file_is_used(tmp_path):
    pinned = SourceFile("x.csv", "https://example.invalid/x.csv", hashlib.sha256(b"ok").hexdigest(), 2)
    path = tmp_path / "src" / "raw" / "x.csv"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"ok")
    assert fetch(pinned, tmp_path, "src", offline=True) == path


@pytest.mark.parametrize("source", COMMITTED, ids=lambda s: s.name)
def test_committed_csvs_meet_the_contract_and_their_pin(source):
    path = source.csv_path()
    check_frame(pd.read_csv(path), source.name)
    prov = json.loads(source.provenance_path.read_text())
    assert prov["output"]["committed"] is True
    assert prov["output"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [f["sha256"] for f in prov["source_files"]] == [f.sha256 for f in source.files]
    if source.pinned_commit:
        assert all(f["url"].startswith("https://raw.githubusercontent.com/") and source.pinned_commit in f["url"]
                   for f in prov["source_files"])


def test_a_source_is_committed_exactly_when_its_licence_permits_redistribution():
    assert COMMITTED, "no committed source"
    for source in SOURCES.values():
        assert source.commit_csv == source.licence.startswith("CC-BY-4.0"), source.name


@pytest.mark.parametrize("source", [MAYN_DEMBERG_2022, MAYN_DEMBERG_2023], ids=lambda s: s.name)
def test_the_github_sources_are_committed_under_cc_by_as_the_campaigns_fitted_them(source):
    """Licensed CC BY 4.0 by their authors on 2026-12-10 (the README of each repository). The committed CSV is the
    one the campaigns fitted, and the licence is recorded with the upstream commit that states it."""
    assert source.commit_csv and source.licence.startswith("CC-BY-4.0")
    assert hashlib.sha256(source.csv_path().read_bytes()).hexdigest() == FITTED_SHA256[source.name]
    prov = json.loads(source.provenance_path.read_text())
    assert prov["licence"] == source.licence and "2026-12-10" in prov["licence"]
    assert prov["output"]["path"].endswith(source.csv_name) and not prov["output"]["path"].startswith("<cache>")


@pytest.mark.parametrize("source", SOURCES.values(), ids=lambda s: s.name)
def test_every_provenance_records_the_command_the_cluster_setup_runs(source):
    """`scripts/rsa/slurm/prepare_data.sh` rebuilds every source with one command and stops when that changes a
    committed file. A provenance file written by another command line (two sources only, say) records that command,
    so the setup's rebuild would differ from it and every sweep would stop at its first step."""
    script = (REPO_ROOT / "scripts" / "rsa" / "slurm" / "prepare_data.sh").read_text()
    (listed,) = re.findall(r"^EXTERNAL_SOURCES=\(([^)]*)\)$", script, flags=re.M)
    assert set(listed.split()) == set(SOURCES)
    assert '-m src.rsa.ingest.run --sources "${EXTERNAL_SOURCES[@]}"' in script
    prov = json.loads(source.provenance_path.read_text())
    assert prov["generation_command"] == f"uv run python -m src.rsa.ingest.run --sources {listed}"


@pytest.mark.parametrize("source", [s for s in SOURCES.values() if not s.commit_csv], ids=lambda s: s.name)
def test_unlicensed_sources_commit_only_a_pin_file(source):
    """No source is unlicensed today, so this has no cases; it is the rule for one added later."""
    assert not (REPO_ROOT / "src" / "pipelines" / "outer_loop" / "projects" / "rsa_reference" / "data"
                / source.csv_name).exists()
    prov = json.loads(source.provenance_path.read_text())
    assert prov["output"]["committed"] is False
    assert prov["pinned_commit"] and len(prov["output"]["sha256"]) == 64
    assert all(f["url"].startswith("https://raw.githubusercontent.com/") and prov["pinned_commit"] in f["url"]
               for f in prov["source_files"])


@pytest.mark.parametrize("source", COMMITTED, ids=lambda s: s.name)
def test_load_forced_choice_reads_every_included_listener_row(source):
    path = source.csv_path()
    df = pd.read_csv(path)
    trials = load_forced_choice(path)
    expected = df[(df.dv == "forced_choice") & df.included]
    assert len(trials.contexts) == len(expected) > 0
    for ctx, choice in zip(trials.contexts, trials.choices):
        assert 0 <= choice < len(ctx.objects)
        assert ctx.messages is not None
        if ctx.utterance is not None:
            assert ctx.utterance in ctx.messages
            assert any(obj[ctx.utterance] for obj in ctx.objects)


def test_combine_pragmods_with_the_committed_sources(tmp_path):
    combined = combine_mod.combine(["pragmods", "mayn_demberg_2026", "sikos_2021"])
    assert list(combined.columns) == COLUMNS
    assert combined["participant_id"].str.split(":").str[0].tolist() == combined["source"].tolist()
    out = tmp_path / "combined.csv"
    combined.to_csv(out, index=False)
    trials = load_forced_choice(out)
    parts = (DEFAULT_TRIALS_CSV, MAYN_DEMBERG_2026.csv_path(), SIKOS_2021.csv_path())
    assert len(trials.contexts) == sum(len(load_forced_choice(p).contexts) for p in parts)
    pragmods_rows = trials.frame[trials.frame["source"] == "pragmods"]
    assert pragmods_rows["messages"].isna().all()  # every feature is a word


def test_combine_refuses_a_duplicate_or_unknown_source():
    with pytest.raises(ValueError, match="twice"):
        combine_mod.combine(["sikos_2021", "sikos_2021"])
    with pytest.raises(ValueError, match="unknown source"):
        combine_mod.combine(["franke_degen_2016"])


def test_combine_names_the_command_for_an_unbuilt_source(tmp_path, monkeypatch):
    """A source without a redistribution licence is built only in the cache. No source is one today, so a
    stand-in is registered for the test."""
    unbuilt = dataclasses.replace(SIKOS_2021, name="no_licence_source", commit_csv=False)
    monkeypatch.setitem(combine_mod.SOURCES, unbuilt.name, unbuilt)
    with pytest.raises(FileNotFoundError, match="src.rsa.ingest.run --sources no_licence_source"):
        combine_mod.combine([unbuilt.name], cache_dir=tmp_path)


def test_duff_et_al_is_documented_as_not_ingested_for_its_feedback():
    assert "duff_mayn_demberg_2026" not in SOURCES
    assert "feedback after every" in NOT_INGESTED["duff_mayn_demberg_2026"]


# derive_roles: shapes columns (circle, triangle, square, green, red, blue),
# original message set {circle, triangle, green, red}.
ORIG = (0, 1, 3, 4)


def _o(*features):
    v = [0] * 6
    for f in features:
        v[f] = 1
    return tuple(v)


def test_simple_implicature_target_is_the_object_without_a_nameable_unique_feature():
    # message red (4): red square (target, square unnameable) vs red triangle (triangle unique).
    objects = [_o(1, 4), _o(2, 4), _o(0, 3)]  # labelled order deliberately wrong
    assert derive_roles(objects, 4, ORIG) == (1, 0, 2)


def test_complex_implicature_target_shares_its_other_feature_with_the_distractor():
    # message red: red circle (target) / red triangle (competitor) / green circle (distractor)
    objects = [_o(0, 4), _o(1, 4), _o(0, 3)]
    assert derive_roles(objects, 4, ORIG) == (0, 1, 2)


def test_twins_and_an_unambiguous_filler_with_swapped_labels():
    twins = [_o(0, 3), _o(0, 3), _o(1, 4)]
    assert derive_roles(twins, 3, ORIG) == (0, 1, 2)
    # item 20 of the 2023 study: labelled target is really the distractor
    item20 = [_o(2, 5), _o(1, 3), _o(0, 4)]
    assert derive_roles(item20, 4, ORIG) == (2, 1, 0)
