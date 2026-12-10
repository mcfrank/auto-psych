"""The clean refit's fit files on Redivis: archive them (2026-12-09), and open the archive to the public.

The fit files (`<theory>.npz`: out-of-fold log predictive density of every trial, one array per corpus block;
`<theory>.json`: convergence and posterior summaries) are not in the repository. Scratch on Sherlock purges after
90 days, so they are archived on Redivis, in the user's own workspace.

The dataset was created private (public_access_level="none"): when it was archived, the npz files and the corpus
held trial-level scores and trials of Mayn & Demberg 2022/2023, which had no licence. Their author licensed both
CC BY 4.0 on 2026-12-10 (docs/auto_rsa/DATASETS.md), and the PI decided the same day to make the dataset public.
`open` does that: it checks that the released files are the manifest's, replaces the descriptions (which said
"private" and "no licence"), and only then sets the public access level. It uploads and deletes nothing.

    python scripts/rsa/challenge/redivis_fits_archive.py manifest <files dir> <manifest.csv>
    python scripts/rsa/challenge/redivis_fits_archive.py stage    <files dir> <manifest.csv>
    python scripts/rsa/challenge/redivis_fits_archive.py verify   <manifest.csv>
    python scripts/rsa/challenge/redivis_fits_archive.py release  <manifest.csv>   # verifies first
    python scripts/rsa/challenge/redivis_fits_archive.py open     <manifest.csv>
    python scripts/rsa/challenge/redivis_fits_archive.py open     <manifest.csv> --tables-in-next-version

`open` first rewords the three tables of the released version. Redivis's documentation does not say whether a
released table's description can be changed; if it refuses, `open` stops there with the dataset still private and
unchanged. `--tables-in-next-version` is for that case only: it rewords the tables in a new version, checks that
the new version's files are still the manifest's, and releases it (same files, new descriptions) before opening.

<files dir> holds `fits/` (the 69 fits as reported: fits_counted, fixed3 at seed 1), `second_seed/`
(`seed0__fixed3_…` and `seed1__<theory>` for closed_c0e3, cons_d2, fixed3) and `corpus/` (corpus_drop2.json, the
corpus every fit used: the npz arrays are in its block and trial order, so the trial-level scores mean nothing
without it). Each subdirectory is one file-index table. Needs REDIVIS_API_TOKEN (a personal token with data write access) in the environment.
"""

import base64
import csv
import hashlib
import inspect
import json
import sys
from pathlib import Path

DATASET = "rsa_open_clean_refit_fits:8xhn"  # mcfrank.rsa_open_clean_refit_fits:8xhn, v1.0 released 2026-12-09
TABLES = {
    "fits": "The 69 fits of the clean refit as reported (fixed3 at sampler seed 1, every other theory at seed 0): "
    "<theory>.npz (float64 out-of-fold log predictive density per trial, one key per corpus block) and "
    "<theory>.json (convergence, fit seconds, settings, each fold's problems and posterior summaries).",
    "second_seed": "Second-seed record: seed1__<theory> for closed_c0e3, cons_d2 and fixed3 (sampler seed 1, same "
    "folds), and seed0__fixed3 (its seed-0 fit, replaced in `fits` by the converged seed-1 fit).",
    "corpus": "corpus_drop2.json: the corpus every fit used (fix B), with every block's trials in the order of the "
    "npz arrays: 123,153 trials in 8 blocks. Block E holds the published trials (pragmods; Sikos et al. 2021; "
    "Mayn & Demberg 2022, 2023, 2026); the other blocks hold this project's own studies. Each trial is a display, "
    "a response, its cross-validation unit and its study; no participant identifiers.",
}
# About the length of the description Redivis accepted on 2026-12-09 (its limit is not documented); what does not fit
# is in USAGE.
DESCRIPTION = (
    "Fit files of the December 2026 clean refit of rational-speech-act (RSA) theories of reference games (the "
    "auto-psych RSA project): 69 fits (a 36-theory factorial grid of standard RSA variants, 31 other theories from "
    "the project's campaigns, a challenge entry and its control), each scored by grouped 5-fold cross-validation "
    "(numpyro NUTS, 4 chains x 1,000 + 1,000, target accept 0.9) on a corpus of 123,153 trials. Table fits: per "
    "theory, an .npz of every trial's out-of-fold log predictive density and a .json of convergence, settings and "
    "posterior summaries. Table second_seed: three flagged theories refitted with sampler seed 1, and one replaced "
    "seed-0 fit. Table corpus: corpus_drop2.json, the corpus every fit used; the npz arrays follow its block and "
    "trial order. Aggregates, reports and the theories' code: github.com/mcfrank/auto-psych, branch auto-psych-open "
    "(data/rsa_open/grid/all_studies_clean/, where redivis_manifest.csv lists every file here with its md5, size, "
    "seed and convergence; docs/auto_open/RSA_GRID_CLEAN_REPORT.md). Private until 2026-12-10, when the last two of the corpus's published sources (Mayn & Demberg "
    "2022, 2023) were licensed CC BY 4.0. Archived by Claude (an AI model) for Michael C. Frank; not reviewed by a "
    "person."
)
# Shown on the dataset's page as its usage notes. CC BY 4.0 for the project's own data is the PI's decision
# (2026-12-10: "we can do CC-BY on our data"); the published sources keep their own licences.
USAGE = (
    "**Licence.** The fit files, and the trials of this project's own studies in the corpus (every block but `E`), "
    "are released under CC BY 4.0. Block `E` of the corpus holds published trials under their sources' licences: "
    "pragmods (MIT), and Sikos et al. (2021) and Mayn & Demberg (2022, 2023, 2026) (CC BY 4.0). If you use them, "
    "cite the original papers: each source's citation, licence and pinned files are in github.com/mcfrank/auto-psych "
    "(branch auto-psych-open) under src/pipelines/outer_loop/projects/rsa_reference/data/ (the *.provenance.json "
    "files).\n\n"
    "**Reading the files.** corpus_drop2.json is `{format, blocks: [{name, link, fixed, trials: [{scene, response, "
    "unit, source}]}]}` (`fixed`, the parameters a block holds fixed, only in block `E`). Each <theory>.npz has one "
    "float64 array per block, keyed by the block's name, in the order of "
    "that block's trials. `unit` is the group (a display or a condition) that cross-validation held out whole, and "
    "the group to cluster standard errors on. No file holds a participant identifier."
)
PUBLIC_ACCESS = "data"  # Redivis: "Anyone can view, query, and download the dataset's data."
RELEASE_NOTES = (
    "Clean refit fits as reported in auto-psych commit b5a28e7c (2026-12-09): 69 fits (56 of 67 converged plus both "
    "challenge fits), the second-seed record (4 fits) and the corpus they were fitted on (corpus_drop2.json)."
)
OPEN_RELEASE_NOTES = (
    "Descriptions only: the files are those of v1.0, byte for byte (checked against the manifest before release). "
    "The tables' descriptions no longer say that Mayn & Demberg 2022 and 2023 have no licence (CC BY 4.0 since "
    "2026-12-10); the dataset is made public with this version."
)


def md5_hex(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def build_manifest(files_dir, out):
    rows = []
    for table in TABLES:
        for p in sorted((Path(files_dir) / table).iterdir()):
            if table == "corpus":
                rows.append({"table": table, "file_name": p.name, "theory": "", "kind": "corpus", "seed": "",
                             "converged": "", "hours": "", "bytes": p.stat().st_size, "md5_hex": md5_hex(p)})
                continue
            stem = p.stem
            seed_prefix, _, theory = stem.partition("__") if "__" in stem else ("", "", stem)
            j = json.loads((p.parent / f"{stem}.json").read_text())
            seed = j["settings"].get("seed", 0)
            if seed_prefix:
                assert seed_prefix == f"seed{seed}", (p, seed_prefix, seed)
            rows.append(
                {
                    "table": table,
                    "file_name": p.name,
                    "theory": theory,
                    "kind": p.suffix.lstrip("."),
                    "seed": seed,
                    "converged": j["converged"],
                    "hours": round(j["seconds"] / 3600, 2),
                    "bytes": p.stat().st_size,
                    "md5_hex": md5_hex(p),
                }
            )
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} files")


def read_manifest(path):
    return list(csv.DictReader(open(path)))


def dataset(version=None):
    import redivis

    return redivis.current_user().dataset(DATASET, version=version)


def index_rows(table):
    """{file_name: row} of a file-index table; {} only when Redivis reports zero rows (the /rows endpoint 500s on an
    empty index table, and any other error must raise, never read as "no files")."""
    from redivis import make_api_request

    table.get()
    if not int(table.properties.get("numRows") or 0):
        return {}
    raw = make_api_request(method="GET", path=f"{table.uri}/rows", query={"maxResults": 10000}, parse_response=False)
    return {d["file_name"]: d for d in map(json.loads, filter(str.strip, raw.text.splitlines()))}


def stage(files_dir, manifest):
    rows = read_manifest(manifest)
    ds = dataset()
    if not ds.exists():
        print(f"creating dataset {DATASET} (private)")
        ds.create(public_access_level="none", description=DESCRIPTION)
    else:
        ds.create_next_version(if_not_exists=True)
    draft = dataset(version="next")
    for table, desc in TABLES.items():
        tb = draft.table(table)
        if not tb.exists():
            tb.create(description=desc, is_file_index=True)
        have = index_rows(tb)
        todo = [r for r in rows if r["table"] == table and r["file_name"] not in have]
        print(f"{table}: {len(have)} present, {len(todo)} to upload")
        if todo:
            tb.add_files(
                files=[
                    {"path": str(Path(files_dir) / table / r["file_name"]), "name": r["file_name"], "size": int(r["bytes"])}
                    for r in todo
                ],
                progress=False,
            )


def verify(manifest, version="next"):
    """Whether a version's files are exactly the manifest's (names, md5s, sizes). `version` None: the current
    released version; "next": the unreleased draft."""
    rows = read_manifest(manifest)
    where = "the released version" if version is None else f"version {version}"
    ds = dataset(version=version)
    ok = True
    for table in TABLES:
        want = {r["file_name"]: r for r in rows if r["table"] == table}
        have = index_rows(ds.table(table))
        missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
        bad = [n for n in set(want) & set(have) if base64.b64decode(have[n]["md5_hash"]).hex() != want[n]["md5_hex"]]
        bad += [n for n in set(want) & set(have) if int(have[n]["size"]) != int(want[n]["bytes"])]
        print(f"{table}: {len(have)} in {where}, {len(want)} expected; missing {missing[:3]}, extra {extra[:3]}, "
              f"md5/size mismatch {sorted(set(bad))[:3]}")
        ok &= not (missing or extra or bad)
    print("VERIFY", "PASS" if ok else "FAIL")
    return ok


def release(manifest):
    if not verify(manifest):
        sys.exit("not released: verification failed")
    dataset(version="next").release(release_notes=RELEASE_NOTES)
    ds = dataset()
    ds.get()
    print("released", ds.properties.get("qualifiedReference"), ds.properties.get("publicAccessLevel"))


def describe_tables(ds, where):
    for table, text in TABLES.items():
        ds.table(table).update(description=text)
        print(f"table {table} of {where}: description replaced")


def open_to_public(manifest, flag=None):
    """Make the dataset public (PI's decision, 2026-12-10). In order, so that a failure leaves it private: the
    released files are the manifest's; the tables' descriptions; the dataset's description and usage notes on every
    released version; the public access level, read back. Any refusal by Redivis raises where it happens."""
    if flag not in (None, "--tables-in-next-version"):
        sys.exit(f"unknown argument {flag!r}: only --tables-in-next-version")
    ds = dataset()
    lacking = {"public_access_level", "description", "usage_markdown"} - set(inspect.signature(ds.update).parameters)
    if lacking:
        sys.exit(f"not opened, nothing was changed: this redivis client's dataset.update has no {sorted(lacking)}; "
                 "upgrade the client (pip install -U redivis) and run again")
    ds.get()
    print("before:", ds.properties.get("qualifiedReference"), "public access", ds.properties.get("publicAccessLevel"))
    if not verify(manifest, version=None):
        sys.exit("not opened: the released files are not the manifest's; nothing was changed")
    if flag is None:
        describe_tables(ds, "the released version")
    else:
        ds.create_next_version(if_not_exists=True)
        describe_tables(dataset(version="next"), "the next version")
        if not verify(manifest, version="next"):
            sys.exit("not opened: the next version's files are not the manifest's; it was not released, and the "
                     "dataset is still private (delete the unreleased version on Redivis)")
        # Wait: Redivis finalizes a release in the background, and what follows must act on the new version.
        dataset(version="next").release(release_notes=OPEN_RELEASE_NOTES, wait_for_finalization=True)
        ds = dataset()
        ds.get()
        print("released", ds.properties.get("qualifiedReference"))
    version = ds
    while version is not None:  # every released version: an earlier one's description stays readable in the history
        version.update(description=DESCRIPTION, usage_markdown=USAGE)
        version = version.previous_version()
    print("dataset: description and usage notes replaced on every released version")
    ds.update(public_access_level=PUBLIC_ACCESS)
    ds = dataset()
    ds.get()
    level = ds.properties.get("publicAccessLevel")
    if level != PUBLIC_ACCESS:
        sys.exit(f"the public access level reads {level!r} after the update, not {PUBLIC_ACCESS!r}: look at the "
                 "dataset on Redivis and report")
    print("OPENED", ds.properties.get("qualifiedReference"), "public access", level)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"manifest": build_manifest, "stage": stage, "verify": verify, "release": release,
     "open": open_to_public}[cmd](*args)
