# The corpus of the clean refit

Written by Claude (cloud session); not reviewed by a person.

**Status, 2026-12-10:** the PI decided today to commit the corpus. `corpus_drop2.json` is on Sherlock and is added
here by the local session (`docs/auto_open/HANDOFF_md_licence.md`, step 4); until that commit this folder holds
only this file.

`corpus_drop2.json` is the corpus every fit of the December 2026 clean refit read (`../all_studies_clean/`):
123,153 trials in 8 blocks, in one JSON file of 44,776,722 bytes, md5 `1b8f44f9e1bc6c760a769078914c36e5`. It is
the file in table `corpus` of the Redivis dataset `mcfrank.rsa_open_clean_refit_fits`, and the `corpus` row of
`../all_studies_clean/redivis_manifest.csv` holds that md5.

| block | trials | what |
|---|---|---|
| `E` | 50,587 | the published trials: pragmods, Sikos et al. 2021, Mayn & Demberg 2022, 2023 and 2026 |
| `closed` | 35,971 | the closed campaign's ten experiments (three chains of three, and the pre-registered final) |
| `pilot1_exp1` | 2,952 | open pilot 1, experiment 1 |
| `pilot1_exp2` | 4,530 | open pilot 1, experiment 2: its choices only (its second measure, a probed rating, is dropped; "fix B" of `docs/auto_open/RSA_GRID_CLEAN_REPORT.md`) |
| `s1_open_exp1` | 4,750 | stage 1, the open chain's experiment 1 |
| `s1_open_exp2` | 3,925 | stage 1, the open chain's experiment 2 |
| `s1_open_exp3` | 6,840 | stage 1, the open chain's experiment 3 (the production study) |
| `s1_fixed` | 13,598 | stage 1, the fixed chain's three experiments as one block |

## Why it matters

- **The scores are in its order.** Each theory's fit file (`<theory>.npz`, on Redivis) and each per-trial score
  export (`../all_studies_clean/per_trial/`, `../all_studies/per_trial/`) has one array per block, in the order of
  that block's trials here. Without the corpus a trial's score cannot be matched to its display and response.
- **A theory can be refitted from the repository alone:**
  `python scripts/rsa/open_compute_checks/rsa_grid.py fit --corpus data/rsa_open/grid/corpus/corpus_drop2.json --grid <theories folder> --index <i> --out <folder>`
  (`--grid`: a folder of theory files with a `models_manifest.yaml`, such as `../discovered/`; `--index`: which one).

## Format

`src/rsa_open/loop/fitting.py` (`write_corpus`, `read_corpus`):

```
{"format": 1,
 "blocks": [{"name": ..., "link": {"name": ..., <options>}, "fixed": {...}  (only when the block fixes a parameter),
             "trials": [{"scene": <the display>, "response": {...}, "unit": ..., "source": ...}, ...]}, ...]}
```

- `scene`: the display (`src/rsa/context.py`, `Context`): `objects` (one row of 0/1 features per object),
  `feature_names`, `utterance` (the index of the word heard; null for a question about the prior), `item`,
  `messages` (the features that have a word; null when all do), and pragmods' `familiarization`, `grayscale`,
  `valence`.
- `response`: numbers only. `{"choice": i}` for a forced choice; the open campaign's paradigms have their own
  fields (`points`, `probe` and `rating`, `target` and `utterance`, and a `second` measure where one was taken).
- `unit`: the group that cross-validation holds out whole (a display or a condition), and the group to cluster
  standard errors on.
- `source`: the trial's study.

There is no participant identifier and no free text in it. `scripts/rsa/challenge/sherlock/check_corpus.py` checks
the file against the manifest's md5, against the committed score indexes' order, and for anything that looks like
a participant id.

## Where it came from

`scripts/rsa/challenge/sherlock/r1_corpus.sbatch` built it on Sherlock in December 2026 with
`rsa_grid.py corpus --studies studies_drop2.yaml` (`../all_studies_clean/per_trial/studies.yaml` describes the
inputs). November's corpus (`../all_studies/`) is the same trials, units and folds with `pilot1_exp2`'s second
measure kept; it is not committed.

It was kept out of the repository until 2026-12-10 because block `E` holds the trials of Mayn & Demberg 2022 and
2023, which had no licence until that day (`docs/auto_rsa/DATASETS.md`).

## Licences

Block `E` keeps its sources' licences (pragmods: MIT; the other four: CC BY 4.0); cite the original papers
(`docs/auto_rsa/DATASETS.md`). The other blocks are this project's own studies; their trials are also in the
de-identified tables of `data/rsa_shared/`.

Like every `data` folder, this one is left out of agent trees (`scripts/rsa/slurm/agent_tree.exclude`): the corpus
holds every study's trials, held-out ones included.
