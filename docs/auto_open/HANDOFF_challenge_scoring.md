# Handoff: score the challenge entry (2026-12-05)

For the Sherlock session. Written by Claude (cloud session); not reviewed by a person. No agents, no Prolific: fits
only.

**Why.** The PI challenged the cloud session to write one memo theory that beats every theory in the all-studies
table and is simpler than the frontier theory. The entry is one file,
`data/rsa_open/challenge/submission/challenge_similar_crowd_noisy_speaker.py` (`docs/auto_open/CHALLENGE.md` has the
theory, how it was found and the local estimates). The cloud session could only estimate its score: its corpus lacks
Mayn & Demberg 2022 and 2023 (no licence, never fetched there). The official score needs the corpus and settings of
the clean refit (`HANDOFF_auto_rsa_refits.md`, R2), which exist only on Sherlock. The PI will have another model
verify the result, so everything below should be reproducible from what comes back.

**Rules.** As in `HANDOFF_auto_rsa_refits.md`: Mayn & Demberg 2022 and 2023 scores come back only as per-unit sums;
never commit their trials or a corpus containing them.

Code: `auto-psych-open` at this handoff's commit or later.

## C1. Check the file (a minute, no fit)

```bash
sha256sum data/rsa_open/challenge/submission/challenge_similar_crowd_noisy_speaker.py
#   49d205f05e6b93e6146c214d8fcac30ac63b151a42bad41000b4f660f8d61cf6
uv run python scripts/rsa/challenge/check_submission.py \
    data/rsa_open/challenge/submission/challenge_similar_crowd_noisy_speaker.py
```

Expect every gate to pass (code gate, theory shape, hand-set numbers, listener and speaker contracts) and the
complexity line to read 7 parameters, Halstead volume 4,188, 0 hand-set numbers. If the hash differs or a gate
fails, stop and report: the entry is this file and no other.

## C2. Fit the entry and its control exactly as the clean refit fitted the discovered theories

Two files, each in a folder with a manifest that `rsa_grid.py` reads:

| folder | theory | what it is |
|---|---|---|
| `data/rsa_open/challenge/submission/` | `challenge_similar_crowd_noisy_speaker` | the entry |
| `data/rsa_open/challenge/control/` | `challenge_control_c1e2_own_speaker` | the closed campaign's best theory, unchanged except that it exposes its own speaker (see below) |

```bash
python scripts/rsa/open_compute_checks/rsa_grid.py fit --corpus <the clean refit's corpus> \
    --grid data/rsa_open/challenge/submission --index 0 --out fits_clean  <the clean refit's settings>
python scripts/rsa/open_compute_checks/rsa_grid.py fit --corpus <the clean refit's corpus> \
    --grid data/rsa_open/challenge/control --index 0 --out fits_clean  <the clean refit's settings>
```

- **The same corpus, the same fix (A or B, whichever R1 chose) and the same settings as every other theory in
  `fits_clean`.** Nothing tuned for this file. If R1 chose fix A, that is `--warmup 3000 --target-accept 0.95`.
- Resources as for one discovered theory (4 CPUs, 16 GB). The cloud session's local run (22 studies, 500 + 500
  iterations) took 87 minutes on 4 cores; with all 24 study columns and the clean settings expect a few times
  that.
- **Why the control.** `closed_c1e2_contrastive_extremity_noisy_speaker` has no `speaker` function, so production
  data (`s1_open_exp3`) are scored on its listener reversed, where it gains almost nothing. The entry exposes its
  speaker. The control gives the closed theory the same advantage, so the comparison is not about that one
  difference. Locally the control scores about 410 above the closed theory and about 310 below the entry.

## C3. Report, page, scores

Add the two folders as further `--extra` arguments to the R3 commands and run them again:

```bash
python scripts/rsa/open_compute_checks/rsa_grid.py report --corpus <corpus> --grid grid36 --out fits_clean \
    --extra data/rsa_open/grid/discovered --extra data/rsa_open/challenge/submission \
    --extra data/rsa_open/challenge/control
python scripts/rsa/open_compute_checks/rsa_grid.py export-scores --corpus <corpus> --fits fits_clean \
    --grid grid36 --extra data/rsa_open/grid/discovered --extra data/rsa_open/challenge/submission \
    --extra data/rsa_open/challenge/control --out per_trial
```

(`grid_viz.py` takes the same `--extra` arguments; its lineage marks read the manifests, where the entry is marked as
having seen every study.)

**Bring back**, into `data/rsa_open/grid/all_studies_clean/` with the rest of the clean refit:
- `challenge_similar_crowd_noisy_speaker.json` and `challenge_control_c1e2_own_speaker.json` (convergence and each
  fold's posterior summaries);
- their per-trial scores in `per_trial/`;
- the report with both rows.

**Report these numbers** (in `RSA_GRID_CLEAN_REPORT.md` or a short `CHALLENGE_SCORING_REPORT.md`):
1. Convergence of the entry in every fold (R-hat, ESS, divergences), and of the control.
2. The entry's pooled score over plain RSA, and its difference from each of these with the unit-clustered SE, pooled
   and per study: the best theory of the clean table, `closed_c1e2_contrastive_extremity_noisy_speaker`,
   `cons_d2_dup_rich_emp_sur_red_asp_int_avo_comp_conf_bind_att`, `fixed2_contrastive_anchor_decision_l2`,
   `fixed3_sole_exclusion_shadowing_heuristic`, the control, and the best grid theory.
3. **Mayn & Demberg 2022 and 2023 separately.** The cloud session never saw these two studies. Its local estimate
   is that the entry trails the closed theory by about 26 on Mayn & Demberg 2026 (the same game); it expects to
   trail by a few tens on the other two.
4. The same differences with production (`s1_open_exp3`) left out, and on the three choice-only blocks (`E`,
   `closed`, `s1_fixed`). The cloud session's local estimate is that without production `fixed2` is ahead of the
   entry by about 220, and that on the choice-only blocks `fixed3` is ahead by about 480: say whether that holds.
5. The entry's Halstead volume next to the frontier's (`src/rsa_open/complexity.py`, active code).

**What the cloud session estimated**, to compare against (22 study columns; local NUTS cross-validation, every fold
converged): the entry +4,461 over plain RSA (+4,452 with quick MAP fits) where the official scores on the same
columns are +3,743 (the superset), +3,722 (closed c1e2) and +3,613 (fixed2). If the official margin over the best
other theory is not clearly positive, the challenge failed, and that is the result to report.

## C4. A held-out test, only if the PI asks for it

Open pilot 1's experiment 3 was collected and never modelled, and the cloud session did not read it
(`scripts/rsa/challenge/build_corpus.py` raises if asked to). It is the one data set no theory in the table was
designed or fitted on, the entry included. **Using it spends it, so this step waits for the PI's word.**

If the PI says yes:
1. Build its block the way the other open-campaign experiments are built (`paradigm_block`, from its frozen paradigm
   and the kept people's rows) and add it to a copy of the corpus as `pilot1_exp3`.
2. For each theory of item 2 above, and plain RSA:
   ```bash
   uv run python scripts/rsa/challenge/transfer.py <corpus with pilot1_exp3> <theory.py> --out heldout \
       --only pilot1_exp3 --assign-folds
   ```
   This fits the theory's parameters (MAP) to every other block, then holds them there and fits only the new block's
   link parameters on four of its five folds, scoring the fifth. Nothing of the block reaches the theory's parameters.
3. Report each theory's summed score on the block and the entry's difference from each, with the unit-clustered SE
   (`scripts/rsa/challenge/compare_local.py` shows how the SE is computed from two `.npz` files).

The fits are MAP, not NUTS: a minute or two per theory. A theory whose link does not exist for the block's response
format cannot be scored, and that is reported as such.

## C5. For the model that verifies the entry

Things worth checking, with where to look:
- **No display-specific or study-specific code.** The file is 44 lines; it reads `ctx.lex`, `ctx.valence`,
  `ctx.feature_count`, `ctx.is_prior`, `ctx.utterance` and `ctx.is_sink` and nothing else.
- **No hand-set numbers** (`magic_number_problems`); the only literals are 1.0, 0 and 1 as identities.
- **One submission.** The file was frozen at commit `b64e6397`, before its NUTS cross-validation, and has not
  changed since (the hash in C1). Its predictions are those of variant `v90_richest`, which quick fits had scored
  before that. `data/rsa_open/challenge/VARIANTS.md` lists the 65 variants scored with their local scores (61
  before the freeze, 4 controls and tests after it), and `data/rsa_open/challenge/variants/` holds each file.
- **The selection was on the same data.** The variants were compared on the same cross-validation folds, and
  the entry is among the best of them, so its local score is optimistic by the usual amount for such a search. The
  drop-one differences in `CHALLENGE.md` (each 4 SE or more, except the framing term) are the guard, and C4 is the
  clean test.
- **The asymmetry.** Every other theory was designed on part of the corpus (its lineage is in the manifests); the
  entry was designed with all of it in view, plus every other theory's code and scores. `CHALLENGE.md` says this
  first.
