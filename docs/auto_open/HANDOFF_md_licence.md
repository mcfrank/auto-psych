# Handoff: Mayn & Demberg 2022 and 2023 are CC-BY now (2026-12-10)

Written by Claude (cloud session); not reviewed by a person. For the local session on Sherlock.

**Nothing here refits a theory, runs an agent or recruits anyone.** It is one export of scores that already exist,
three times, and some wording. About an hour of a small interactive job.

## What changed

- On 2026-12-10 the author of the two GitHub repositories added CC-BY 4.0 to their READMEs:
  - `sashamayn/refgame_stimuli_methods` (Mayn & Demberg 2023), commit `1cefcf4`;
  - `sashamayn/refgame_cogsci22` (Mayn & Demberg 2022), commit `da9eb84`.
- The PI decided that their trials can now be committed.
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
files. Two more sentences name the old rule and are left for step 4, because they depend on the PI's decisions:
`data/rsa_open/grid/all_studies_clean/README.md` ("They hold trial-level data of the unlicensed studies: keep the
dataset private") and the corpus sentence itself. `challenge/README.md` says the pairwise file holds study sums
only; that stays true.

Commit (exports and READMEs) and push to `auto-psych-open`. The cloud session then exports to auto-rsa.

### 4. Two things for the PI to decide; do neither without being told

- **The corpus.** `corpus_drop2.json` (and November's corpus) were kept off the repository only because they contain
  these trials. They could now be committed, if under the export's 50 MB limit, which would let anyone refit a
  theory from the repository alone. Report each corpus's size.
- **The Redivis archive.** `mcfrank.rsa_open_clean_refit_fits` is private, and its description
  (`scripts/rsa/challenge/redivis_fits_archive.py`) says it holds unlicensed trials and must not be shared. The
  reason no longer holds. Whether to reword it, or make the dataset public, is the PI's call.

## Report back

- The two sha256 pairs of step 1, and whether the rebuild left the checkout clean.
- For each export: the `check_export.py` output and the two largest differences of step 2.
- The corpus sizes of step 4.
- The commit pushed.
