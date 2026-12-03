# Per-trial scores: the grid and the first seed and discovered theories on the committed literature

Out-of-fold log predictive density of every trial, from the cloud run of `docs/auto_open/RSA_GRID.md` (2026-11-15/16;
grouped 5-fold CV, 4 chains × 500 + 500, `scripts/rsa/open_compute_checks/literature_refit.py`): the 36 grid theories
and the 9 seed and discovered theories that the stage-1 literature refit had fitted with the same corpus and folds.

- `index.json.gz`: each block's per-trial study and unit labels (`rsa_grid.py export-scores`).
- `<theory>.npz`: float32, key `E` (one score per trial, in the corpus's order).
- The corpus is rebuilt from the committed CSVs: `python scripts/rsa/open_compute_checks/rsa_grid.py corpus --studies
  data/rsa_open/grid/literature/studies.yaml --out corpus.json` (27,949 trials, 164 units).
