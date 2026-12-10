"""Opening the clean refit's Redivis archive to the public (scripts/rsa/challenge/redivis_fits_archive.py `open`).

The archive was private while two of its corpus's sources had no licence. Opening it must not let the public read a
description that says "private" or "no licence", and must not open files other than the manifest's. Redivis is
replaced here by a stand-in that records every write in order; what Redivis itself accepts is checked on Sherlock.
"""

import base64
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path("scripts/rsa/challenge/redivis_fits_archive.py")
FILES = {
    "fits": {"plain.npz": ("a" * 32, 10), "plain.json": ("b" * 32, 11)},
    "second_seed": {"seed1__plain.npz": ("c" * 32, 12)},
    "corpus": {"corpus_drop2.json": ("d" * 32, 13)},
}


class Refused(Exception):
    pass


class State:
    """One dataset: released versions (oldest first), perhaps an unreleased `next`, and a log of every write."""

    def __init__(self, files, refuse_released_tables=False):
        self.access = "none"
        self.released = ["v1.0"]
        self.files = {"v1.0": {t: dict(f) for t, f in files.items()}}
        self.description = {"v1.0": "PRIVATE: no licence; do not make this dataset public"}
        self.usage = {}
        self.table_description = {("v1.0", t): "old" for t in files}
        self.refuse_released_tables = refuse_released_tables
        self.log = []

    def resolve(self, version):
        return self.released[-1] if version is None else version


class Table:
    def __init__(self, state, version, name):
        self.state, self.version, self.name = state, version, name
        self.uri = f"/{version}/{name}"
        self.properties = {}

    def get(self):
        self.properties = {"numRows": len(self.state.files[self.version][self.name])}
        return self

    def update(self, *, description=None):
        if self.version != "next" and self.state.refuse_released_tables:
            raise Refused("a released table cannot be changed")
        self.state.table_description[(self.version, self.name)] = description
        self.state.log.append(("table", self.version, self.name))


class Dataset:
    def __init__(self, state, version=None):
        self.state, self.version = state, state.resolve(version)
        self.properties = {}

    def get(self):
        self.properties = {"qualifiedReference": f"user.archive:{self.version}", "publicAccessLevel": self.state.access}
        return self

    def table(self, name):
        return Table(self.state, self.version, name)

    def update(self, *, public_access_level=None, description=None, usage_markdown=None):
        if description is not None:
            self.state.description[self.version] = description
            self.state.log.append(("description", self.version))
        if usage_markdown is not None:
            self.state.usage[self.version] = usage_markdown
        if public_access_level is not None:
            self.state.access = public_access_level
            self.state.log.append(("access", public_access_level))

    def create_next_version(self, *, if_not_exists=False):
        current = self.state.released[-1]
        self.state.files["next"] = {t: dict(f) for t, f in self.state.files[current].items()}
        for (version, name), text in list(self.state.table_description.items()):
            if version == current:
                self.state.table_description[("next", name)] = text
        self.state.description["next"] = self.state.description[current]

    def release(self, *, release_notes=None, wait_for_finalization=False):
        assert self.version == "next"
        # Redivis finalizes a release in the background; until then the current version is still the old one.
        assert wait_for_finalization, "the new version must be current before it is described and opened"
        tag = "v1.1"
        self.state.files[tag] = self.state.files.pop("next")
        self.state.description[tag] = self.state.description.pop("next")
        for (version, name), text in list(self.state.table_description.items()):
            if version == "next":
                self.state.table_description[(tag, name)] = self.state.table_description.pop((version, name))
        self.state.released.append(tag)
        self.state.log.append(("release", tag, release_notes))

    def previous_version(self):
        i = self.state.released.index(self.version)
        return Dataset(self.state, self.state.released[i - 1]) if i else None


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """(the script as a module, the manifest's path, a function that installs a stand-in Redivis and returns it)."""
    manifest = tmp_path / "manifest.csv"
    lines = ["table,file_name,theory,kind,seed,converged,hours,bytes,md5_hex"]
    lines += [f"{t},{n},,,,,,{size},{md5}" for t, files in FILES.items() for n, (md5, size) in files.items()]
    manifest.write_text("\n".join(lines) + "\n")
    spec = importlib.util.spec_from_file_location("redivis_fits_archive", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def install(**kwargs):
        state = State(FILES, **kwargs)

        def rows(*, method, path, query, parse_response):
            _, version, name = path.split("/")[:3]
            text = "\n".join(json.dumps({"file_name": n, "size": size,
                                         "md5_hash": base64.b64encode(bytes.fromhex(md5)).decode()})
                             for n, (md5, size) in state.files[version][name].items())
            return types.SimpleNamespace(text=text)

        fake = types.ModuleType("redivis")
        fake.current_user = lambda: types.SimpleNamespace(dataset=lambda name, version=None: Dataset(state, version))
        fake.make_api_request = rows
        monkeypatch.setitem(sys.modules, "redivis", fake)
        return state

    return mod, manifest, install


def test_the_public_texts_say_nothing_of_a_private_or_unlicensed_dataset(archive):
    mod, _, _ = archive
    for text in (mod.DESCRIPTION, mod.USAGE, *mod.TABLES.values()):
        lowered = text.lower()
        assert not any(w in lowered for w in ("private:", "no licence", "do not make", "outside the lab", "must stay"))
    assert "CC BY 4.0" in mod.USAGE and "Mayn & Demberg" in mod.USAGE and "cite" in mod.USAGE
    # the project's own trials and fit files carry an explicit licence (PI, 2026-12-10), apart from the sources'
    own, sources = mod.USAGE.split("\n\n")[0].split("Block `E`")
    assert "this project's own" in own and "CC BY 4.0" in own and "MIT" in sources


def test_open_rewords_the_archive_and_only_then_makes_it_public(archive):
    mod, manifest, install = archive
    state = install()
    mod.open_to_public(str(manifest))
    assert state.access == "data" and state.released == ["v1.0"]
    assert state.description["v1.0"] == mod.DESCRIPTION and state.usage["v1.0"] == mod.USAGE
    assert {name: state.table_description[("v1.0", name)] for name in FILES} == mod.TABLES
    assert state.log[-1] == ("access", "data")
    assert [entry[0] for entry in state.log].count("access") == 1


def test_open_changes_nothing_when_the_released_files_are_not_the_manifests(archive):
    mod, manifest, install = archive
    state = install()
    state.files["v1.0"]["corpus"]["corpus_drop2.json"] = ("e" * 32, 13)
    with pytest.raises(SystemExit, match="not opened"):
        mod.open_to_public(str(manifest))
    assert state.access == "none" and state.log == []


def test_a_refused_table_description_leaves_the_dataset_private(archive):
    mod, manifest, install = archive
    state = install(refuse_released_tables=True)
    with pytest.raises(Refused):
        mod.open_to_public(str(manifest))
    assert state.access == "none" and state.released == ["v1.0"]
    assert state.description["v1.0"].startswith("PRIVATE")


def test_tables_can_be_reworded_in_a_new_version_with_the_same_files(archive):
    mod, manifest, install = archive
    state = install(refuse_released_tables=True)
    mod.open_to_public(str(manifest), "--tables-in-next-version")
    assert state.released == ["v1.0", "v1.1"] and state.files["v1.1"] == state.files["v1.0"]
    assert {name: state.table_description[("v1.1", name)] for name in FILES} == mod.TABLES
    assert state.description["v1.1"] == mod.DESCRIPTION == state.description["v1.0"]
    assert state.access == "data" and state.log[-1] == ("access", "data")


def test_open_rejects_an_unknown_argument(archive):
    mod, manifest, install = archive
    state = install()
    with pytest.raises(SystemExit, match="unknown"):
        mod.open_to_public(str(manifest), "--force")
    assert state.access == "none" and state.log == []


def test_open_changes_nothing_with_a_client_too_old_to_set_the_usage_notes(archive, monkeypatch):
    """Found before the first write, not after the tables were reworded."""
    mod, manifest, install = archive
    state = install()

    def update(self, *, public_access_level=None, description=None):
        raise AssertionError("must not be called")

    monkeypatch.setattr(Dataset, "update", update)
    with pytest.raises(SystemExit, match="usage_markdown"):
        mod.open_to_public(str(manifest))
    assert state.access == "none" and state.log == []
