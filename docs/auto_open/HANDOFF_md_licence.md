# Handoff: Mayn & Demberg 2022 and 2023 are CC-BY now (2026-12-10)

Written by Claude (cloud session); not reviewed by a person. For the local session on Sherlock.

**Updated later on 2026-12-10:** the PI decided the two questions the first version left open ("Let's open the
Redivis and add the corpus"). Steps 4 and 5 are now tasks, and step 5 makes a dataset public.

**Closed, 2026-12-10.** Every step is done. Steps 1 to 4: Sherlock, commit `4e8fdf38` (tables identical, the
three exports at trial level, the corpus committed and checked). Steps 5 and 6: Sherlock, commit `b7c57c8a` (the
archive opened at v1.0 with no new version; the READMEs and both reports say so). The cloud session then read
the dataset without credentials: public access `data`, the new description, the usage notes stating CC BY 4.0 for
the project's own data (the PI: "we can do CC-BY on our data"), and no table description saying "no licence".
What follows is kept as the record of what was asked.

**Nothing here refits a theory, runs an agent or recruits anyone.** It is one export of scores that already exist,
three times, one file copied into the repository, one change of a Redivis dataset's descriptions and access, and
some wording. About an hour of a small interactive job.

## What changed

- On 2026-12-10 the author of the two GitHub repositories added CC-BY 4.0 to their READMEs:
  - `sashamayn/refgame_stimuli_methods` (Mayn & Demberg 2023), commit `1cefcf4`;
  - `sashamayn/refgame_cogsci22` (Mayn & Demberg 2022), commit `da9eb84`.
- The PI decided that their trials can now be committed, and then (the same day) that the clean refit's corpus
  goes into the repository and that its Redivis archive is made public.
- The cloud session checked both READMEs, and that the licence commits change no data file: the files at the pinned
  commits (`d7d4aec`, `b3a2b5e`) have the pinned sha256s.

## What the cloud session did (branch `auto-psych-open`)

- `src/rsa/ingest/mayn_demberg.py`: both sources are CC-BY and `commit_csv=True`; the licence commits are recorded.
- `mayn_demberg_2022_trials.csv` and `mayn_demberg_2023_trials.csv` are committed under
  `src/pipelines/outer_loop/projects/rsa_reference/data/`, with their provenance files. They were rebuilt from the
  pinned raw files and have the sha256s the old pin files recorded (`67ec3f8b…`, `5a596790…`), so they are byte for
  byte the tables every fit read. `tests/test_rsa_ingest_common.py` holds those two hashes.
- Their provenance files change only in the licence, the output path and `committed`. They record the command
  `prepare_data.sh` runs (all four sources), as before, so that its rebuild leaves the checkout clean; a test now
  requires that of every source. The cloud container could not fetch the 2026 source from OSF, so that command was
  not run here whole: the two tables were built from it offline, source by source. Step 1 runs it whole.
- `scripts/rsa/slurm/agent_tree.exclude` already keeps the whole data directory out of agent trees
  (`tests/test_agent_tree_isolation.py` and `tests/test_rsa_slurm_scripts.py` pass), so no agent sees the new files.
- `scripts/rsa/open_compute_checks/rsa_grid.py`: `RESTRICTED_STUDIES` is empty. `export-scores` now writes these
  studies' scores per trial, like every other study's. An export records the studies it summed in its own
  `restricted_studies`, so the committed exports still describe themselves correctly.
- `scripts/rsa/challenge/sherlock/check_export.py` reads `restricted_studies` from the export it checks and requires
  it to equal the code's. It was run here only on a six-trial synthetic export.
- `scripts/rsa/export_auto_rsa.py` exports the two CSVs to auto-rsa.
- Documents: `docs/auto_rsa/DATASETS.md` (a dated update), the data README, `CLAUDE.md`, `data/rsa/README.md`.
  Documents written before 2026-12-10 are left as they were.

- For step 4: `data/rsa_open/grid/corpus/README.md` (the corpus's place and description) and
  `scripts/rsa/challenge/sherlock/check_corpus.py` (the file is the archived one, it holds only displays, numeric
  responses and unit labels, and the committed score indexes follow its order). Tested here on a six-trial corpus
  (`tests/test_rsa_corpus_check.py`), never on the real file.
- For step 5: `scripts/rsa/challenge/redivis_fits_archive.py` has an `open` command and new public texts
  (`DESCRIPTION`, `USAGE`, the `corpus` table's description). Tested here against a stand-in for the Redivis client
  (`tests/test_rsa_redivis_archive.py`), never against Redivis: the cloud session has no token.

The rule itself stays: a source without a licence commits only its pin file, and its scores are exported as
per-unit sums. No source is one today.

## What is asked of Sherlock

### 1. Pull and check the tables

```bash
git pull origin auto-psych-open
D=src/pipelines/outer_loop/projects/rsa_reference/data
sha256sum $D/mayn_demberg_2022_trials.csv data/rsa/external/mayn_demberg_2022/mayn_demberg_2022_trials.csv
sha256sum $D/mayn_demberg_2023_trials.csv data/rsa/external/mayn_demberg_2023/mayn_demberg_2023_trials.csv
uv run pytest -q tests/test_rsa_ingest_common.py tests/test_rsa_ingest_mayn_demberg.py
uv run python -m src.rsa.ingest.run --sources mayn_demberg_2026 mayn_demberg_2023 mayn_demberg_2022 sikos_2021
git status --short $D
```

Each pair must be identical. If one is not, stop and report: it would mean the fits read another table than the
committed one. The rebuild must leave `git status` empty: every committed table and provenance file comes out
byte for byte. Run the command exactly as written (the provenance records its arguments, so `--offline` or
`--cache-dir` would change every provenance file); it reads Sherlock's cache of the raw files and downloads only
what is missing. If the checkout is not clean, report the diff and restore with `git checkout -- $D`.

### 2. Export the per-trial scores again

Three committed exports hold the two studies as per-unit sums (86 and 172 units):

| export | theories | made by |
|---|---|---|
| `data/rsa_open/grid/all_studies_clean/per_trial/` | 69 | `scripts/rsa/challenge/sherlock/r3_counted.sh` (its `export-scores` line, on `fits_counted`) |
| `data/rsa_open/grid/all_studies/per_trial/` | 63 | November's `export-scores` on November's fits and corpus |
| `data/rsa_open/live_v2/cross_refit/per_trial/` | 13 | the cross refit's `export-scores` |

For each, run only the `export-scores` command again, with the same corpus, fits and `--extra` arguments as before,
from the updated code. Do not rerun `report`, `grid_viz.py` or any analysis: nothing they produce changes.

Then, for each:

```bash
python scripts/rsa/challenge/sherlock/check_export.py <corpus.json> <fits dir> <new per_trial dir> <number of theories>
```

Expected: `ALL OK`, the first line reading `the export's restricted studies [] are the code's []`, and every block
with no unit sums. Also compare against the committed export: for every theory and block, the new per-trial array
restricted to the studies the old one had per trial must equal the old array, and the new scores of each 2022 or
2023 unit must sum to the old unit sum (to float32 rounding). Report the largest difference of each kind.

`data/rsa_open/grid/literature/per_trial/` has no unit sums (the literature grid was fitted without the two
studies); leave it.

### 3. Update the wording beside the exports

Each of the three `per_trial/README.md` files says the two studies have no licence, describes `E__unit_sums`, and
says the corpus is not committed because it contains the unlicensed trials. Rewrite those paragraphs for the new
files. `challenge/README.md` says the pairwise file holds study sums only; that stays true.

### 4. Commit the corpus (PI, 2026-12-10)

Only `corpus_drop2.json`, the corpus every fit of the clean refit read. Its place and its README are already in
the repository.

```bash
C=data/rsa_open/grid/corpus/corpus_drop2.json
cp "$SCRATCH/auto-psych/refits_1203/corpus_drop2.json" $C
python scripts/rsa/challenge/sherlock/check_corpus.py $C data/rsa_open/grid/all_studies_clean/redivis_manifest.csv \
    data/rsa_open/grid/all_studies_clean/per_trial data/rsa_open/grid/all_studies/per_trial
```

Expected: 44,776,722 bytes, md5 `1b8f44f9e1bc6c760a769078914c36e5`, 123,153 trials in 8 blocks, four `ok` lines
and `ALL OK`. The check passes against a score index made before or after step 2. (November's export is listed
too: its corpus differs from this one only in `pilot1_exp2`'s second measure, so its index is in this order.)

If any line says `FAIL`, do not commit the file: report the output, which holds counts and field names only. A
failure of the content check on a response field that is in fact a number or a word of the display would be the
check's mistake, not the corpus's; report it and the cloud session fixes the check.

Then delete the "Status, 2026-12-10" paragraph of `data/rsa_open/grid/corpus/README.md`, correct anything in that
README the real file contradicts, and commit the file with it.

November's corpus and `corpus_heldout.json` are not asked for. Report their sizes.

### 5. Open the Redivis archive (PI, 2026-12-10)

After step 4's check passed: the corpus in the archive is that same file. `REDIVIS_API_TOKEN` in the environment,
as when the archive was made; never print it.

```bash
python scripts/rsa/challenge/redivis_fits_archive.py open data/rsa_open/grid/all_studies_clean/redivis_manifest.csv
```

In this order, so that a failure leaves the dataset private:

1. it checks that the released version's files are the manifest's (names, md5s, sizes) and stops if not;
2. it replaces the three tables' descriptions (the `corpus` one says "no licence");
3. it replaces the dataset's description (which says "PRIVATE ... do not make this dataset public") and sets its
   usage notes (the sources' licences, citation, how to read the files) on every released version;
4. it sets the public access level to `data` ("anyone can view, query, and download the dataset's data"), reads it
   back, and prints `OPENED ... public access data`.

It uploads and deletes nothing. Read `DESCRIPTION` and `USAGE` in the script before running it: they were written
without the files in view, and are about to be public. Correct a wrong fact there (and say so in the commit);
leave the wording otherwise. They point to auto-psych, which is public, not to auto-rsa, which is not yet. `USAGE`
states CC BY 4.0 for the project's own trials and fit files (the PI's decision, 2026-12-10) and the published
sources' own licences. `open` can be run again to change the texts.

**If it stops at step 2** because Redivis will not change a released table (its documentation does not say): the
dataset is still private, with its old description; at most a table's description changed. Then, and only then:

```bash
python scripts/rsa/challenge/redivis_fits_archive.py open data/rsa_open/grid/all_studies_clean/redivis_manifest.csv --tables-in-next-version
```

which rewords the tables in a new version, checks that version's files against the manifest, releases it (the
same files; the release notes say so) and goes on with steps 3 and 4.

**If it fails anywhere else, or in a way this does not describe, stop.** Do not improvise on a dataset that is
public or about to be. Report the lines it printed, the error, and what the dataset's page shows (access level,
versions, description).

### 6. Wording that steps 4 and 5 make untrue (only after both succeeded)

- `data/rsa_open/grid/all_studies_clean/README.md`, the bullet "The fit files and corpus": the dataset is public
  since 2026-12-10, and the corpus is also in `../corpus/`.
- `scripts/rsa/challenge/sherlock/README.md`: the first paragraph (the corpus is "not in this repository"), the
  `r1_corpus.sbatch` row ("Sherlock only"), the paragraph "The fits themselves" ("private ... must stay private")
  and the note on the transfer files below it.
- `redivis_manifest.csv` stays as it is, unless step 5 released a new version; then say which version it
  describes wherever the version is named.
- `RSA_GRID_CLEAN_REPORT.md` and `CHALLENGE_SCORING_REPORT.md` are dated reports. Leave their text; where a list
  of what is committed or private is now wrong, add one dated line under it.

Commit (exports, READMEs, the corpus) and push to `auto-psych-open`. The cloud session then adds the corpus to the
export, exports to auto-rsa and updates its README.

## Report back

- The two sha256 pairs of step 1, and whether the rebuild left the checkout clean.
- For each export: the `check_export.py` output and the two largest differences of step 2.
- The `check_corpus.py` output of step 4, and the sizes of the two other corpora.
- Every line `open` printed in step 5, whether `--tables-in-next-version` was needed, and the dataset's version
  and access level afterwards.
- The commit pushed.
