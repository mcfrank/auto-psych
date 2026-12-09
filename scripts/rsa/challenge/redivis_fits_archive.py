"""Archive the clean refit's fit files on Redivis (private dataset in the user's own workspace).

The fit files (`<theory>.npz`: out-of-fold log predictive density of every trial, one array per corpus block;
`<theory>.json`: convergence and posterior summaries) cannot be committed: the npz files hold trial-level scores
of Mayn & Demberg 2022/2023, which have no licence (the repo keeps them only as per-unit sums,
data/rsa_open/grid/all_studies_clean/per_trial/). Scratch on Sherlock purges after 90 days, so this archives them.
The dataset is created private (public_access_level="none") and must stay so.

    python scripts/rsa/challenge/redivis_fits_archive.py manifest <files dir> <manifest.csv>
    python scripts/rsa/challenge/redivis_fits_archive.py stage    <files dir> <manifest.csv>
    python scripts/rsa/challenge/redivis_fits_archive.py verify   <manifest.csv>
    python scripts/rsa/challenge/redivis_fits_archive.py release  <manifest.csv>   # verifies first

<files dir> holds `fits/` (the 69 fits as reported: fits_counted, fixed3 at seed 1), `second_seed/`
(`seed0__fixed3_…` and `seed1__<theory>` for closed_c0e3, cons_d2, fixed3) and `corpus/` (corpus_drop2.json, the
corpus every fit used: the npz arrays are in its block and trial order, so the trial-level scores mean nothing
without it). Each subdirectory is one file-index table. Needs REDIVIS_API_TOKEN (a personal token with data write access) in the environment.
"""

import base64
import csv
import hashlib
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
    "npz arrays. Contains the trials of Mayn & Demberg 2022/2023 (no licence) and the lab's own studies; no "
    "participant identifiers.",
}
DESCRIPTION = (
    "Fit files of the December 2026 clean refit of the RSA reference-game theory grid on every study (auto-psych, "
    "branch auto-psych-open; report docs/auto_open/RSA_GRID_CLEAN_REPORT.md, challenge scoring "
    "docs/auto_open/CHALLENGE_SCORING_REPORT.md, aggregates in data/rsa_open/grid/all_studies_clean/). Grouped 5-fold "
    "CV, numpyro NUTS, 4 chains x 1,000 + 1,000, target accept 0.9; corpus with open pilot 1 experiment 2's rating "
    "measure dropped (fix B); table corpus holds that corpus, whose block and trial order the npz arrays follow. "
    "PRIVATE: the corpus and the npz files contain trials and trial-level scores of Mayn & Demberg 2022 and 2023, "
    "which have no licence for redistribution; do not make this dataset public or share it outside the lab. "
    "manifest.csv in the repo (data/rsa_open/grid/all_studies_clean/redivis_manifest.csv) lists every file with "
    "its md5, size, seed and convergence. Archived by Claude Opus 5.5 for Michael C. Frank; not reviewed by a person."
)
RELEASE_NOTES = (
    "Clean refit fits as reported in auto-psych commit b5a28e7c (2026-12-09): 69 fits (56 of 67 converged plus both "
    "challenge fits), the second-seed record (4 fits) and the corpus they were fitted on (corpus_drop2.json)."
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


def verify(manifest):
    rows = read_manifest(manifest)
    draft = dataset(version="next")
    ok = True
    for table in TABLES:
        want = {r["file_name"]: r for r in rows if r["table"] == table}
        have = index_rows(draft.table(table))
        missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
        bad = [n for n in set(want) & set(have) if base64.b64decode(have[n]["md5_hash"]).hex() != want[n]["md5_hex"]]
        bad += [n for n in set(want) & set(have) if int(have[n]["size"]) != int(want[n]["bytes"])]
        print(f"{table}: {len(have)} in draft, {len(want)} expected; missing {missing[:3]}, extra {extra[:3]}, "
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


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"manifest": build_manifest, "stage": stage, "verify": verify, "release": release}[cmd](*args)
