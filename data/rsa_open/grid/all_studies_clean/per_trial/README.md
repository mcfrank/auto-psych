# Per-trial scores: the clean refit

Written by Claude Opus 5.5; not reviewed by a person.

Out-of-fold log predictive density of every trial, from the clean refit (2026-12-04 to 12-09; fix B, see
`../README.md`; grouped 5-fold CV, 4 chains × 1,000 + 1,000, dense mass, target accept 0.9, seed 0; `fixed3` at seed 1, whose
refit converged). Re-exported 2026-12-10 (`docs/auto_open/HANDOFF_md_licence.md`, step 2), when Mayn & Demberg 2022 and 2023 were licensed
CC BY 4.0: their trials are now scored one by one, like every other study's. It covers:
- the 36 grid theories;
- the 31 seed and discovered theories;
- the challenge entry and its control.

**Eleven fits are flagged as not converged** (`docs/auto_open/RSA_GRID_CLEAN_REPORT.md` §2; the flag is in each
`../<theory>.json`).

- `index.json.gz`: each block's per-trial study and unit labels (`rsa_grid.py export-scores`).
- `<theory>.npz`: float32, one key per block, one score per trial in the corpus's order. Block `pilot1_exp2` is
  scored on its choices only.
- Every trial of every study is scored one by one, Mayn & Demberg 2022 and 2023 included; the index's
  `restricted_studies` is empty and no block has `__unit_sums`. (The earlier export, of 2026-12-09, held those two studies as
  per-unit sums, because they had no licence then.)
- `studies.yaml`: what the corpus was built from, with paths described rather than absolute. The corpus itself is
  committed as `../../corpus/corpus_drop2.json` (README there); the arrays follow its block and trial order.

Checked on export (`check_export.py`):
- the totals match the fits to 0.0001 nats;
- no unit label looks like a participant id;
- no study is held as unit sums;
- on the studies the earlier export already had per trial, the scores are identical to it, and the 2022 and 2023
  scores sum per unit to its unit sums (largest difference 7.6e-06 nats);
- the corpus's order matches this index (`check_corpus.py`).
