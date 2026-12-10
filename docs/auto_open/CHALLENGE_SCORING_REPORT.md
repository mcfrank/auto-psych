# Scoring the challenge entry on Sherlock (2026-12-09)

Written by Claude Opus 5.5 from the Sherlock run of `HANDOFF_challenge_scoring.md` (C1-C4); not reviewed by a person.
The entry and the challenge are described in `CHALLENGE.md`. The clean refit it is scored against is in
`RSA_GRID_CLEAN_REPORT.md`. Final: the last fit, `closed_c1e3`, finished on 2026-12-09, not converged, at +2,967
(the entry is 1,578 ahead). It, `closed_c0e1` and `closed_c0e2` (finished 2026-12-07, not converged) all score
below the entry and below `closed_c0e3`, and change nothing here.

**Bottom line.**
- **By the challenge's measure the entry passes: it has the highest pooled score in the clean table.** It scores
  +4,545 over plain RSA, ahead of every other theory.
  - The nearest is `closed_c0e3`, by 441 (SE 176, 2.5 SE). Its fit is flagged as not converged, and a second-seed
    refit failed too, in another fold. But the two seeds score within 6 nats of each other, and the margin over the
    seed-1 fit is 447 (SE 180, 2.5 SE). So the margin is not an artifact of the stuck chain. It is still only 2.5 SE.
  - Next come its own control, by 327 (4.0 SE), and the superset, by 666 (5.3 SE).
  - Against every converged theory other than its control, the margin is at least 758 and at least 3.3 SE.
- **The win is not uniform. The entry gets it from the open-ended studies, and loses on plain forced choice.**
  - Without production (`s1_open_exp3`), `fixed2` is ahead by 313 (3.6 SE). The cloud session estimated 220.
  - On the three choice-only blocks, `fixed3` is ahead by 651 (6.8 SE; the cloud estimated 480), `fixed2` by 274
    (3.5 SE), and `closed_c0e3` by 168 (2.3 SE). (`fixed3` at its converged second seed; its stuck first fit was
    ahead by 557.)
  - Both of the cloud session's estimates hold, a little larger.
- **On held-out data the entry ties plain RSA.** On open pilot 1's experiment 3 (a slider task no theory had seen) it
  ties plain RSA, `closed_c1e2`, its control and the best grid theory, all within about 1 nat. It beats `fixed2`,
  `cons_d2`, `fixed3` and `closed_c0e3` by 279-741. `closed_c0e3`, the best other theory in-sample, transfers worst
  (entry +741, 5.2 SE).
- **Both challenge fits converge** in every fold.
- **Its Halstead volume is 4,188.** That is 11% below `closed_c1e2` (4,727), a third of `closed_c0e3`, `cons_d2`,
  `fixed2` and `fixed3` (11,257-13,838), and 1.8 times the best grid theory (2,371).

**Second seed: which fit counts (rule fixed 2026-12-07 10:40 PT, before any second-seed result existed).**
The PI asked for second-seed refits of the three flagged theories that matter for the challenge comparison:
`closed_c0e3`, `cons_d2` and `fixed3` (job 55035160, sampler seed 1, the same folds, corpus, settings and theory
files; `scripts/rsa/challenge/sherlock/seed1.sbatch`, code c6e15cd). When this rule was committed the three fits had run
about 40 minutes and none had finished. For each of the three:
- **if the seed-1 fit converges** (the clean refit's gate, in all five folds), it counts: its scores replace seed 0's
  in every table and in the entry's margins, and the seed-0 fit is reported beside it;
- **if it does not converge**, both fits are reported and seed 0's scores stay the ones that count.
(Seed 0 converged for none of the three, so the case of two converged fits cannot arise.) The rule was proposed by
the driver session for `closed_c0e3` and passed on by the PI; it is applied unchanged, and to all three.

**Outcome (2026-12-08).** `fixed3` converged at seed 1 (1.5 hours), so its seed-1 scores count everywhere in this
report and in `data/rsa_open/grid/all_studies_clean/` (its seed-0 record is in `second_seed/seed0/`).
`closed_c0e3` (stuck in fold 2) and `cons_d2` (stuck in fold 0, on all 41 parameters) did not, so their seed-0 scores
stay; their seed-1 records and scores are in `second_seed/`. Details: `RSA_GRID_CLEAN_REPORT.md` §2.

## C1. Hash and gate check

- The submission's sha256 matches `49d205f0…`.
- `check_submission.py`:
  - passes code, shape, no hand-set numbers, and the listener and speaker contracts on 220 displays;
  - 7 parameters;
  - active code: 44 lines, 648 AST nodes, Halstead volume 4,188, 734 compressed bytes, 0 hand-set numbers.

## C2. The fits

- **How they were run:** exactly like the clean refit's other theories. Same fix-B corpus, default settings, 5
  folds.
  - Clone at af896c84; its fitting code is identical to the clean refit's b3a5f096.
  - Run on `normal` (sh04 nodes), job 54822090.
- **The entry converged in every fold** in 1.6 hours: worst R-hat 1.00, smallest bulk ESS 3,990, no divergences.
- **The control converged in every fold** in 2.4 hours: worst R-hat 1.01, smallest bulk ESS 4,064, no divergences.

## C3. The entry against the field

**Pooled, over plain RSA (24 study columns):**

| theory | over plain RSA | converged |
|---|---|---|
| **entry** (`challenge_similar_crowd_noisy_speaker`) | **+4,545** | yes |
| control (`challenge_control_c1e2_own_speaker`) | +4,218 | yes |
| `closed_c0e3_boundary_avoidable_ambiguity_listener` (best other theory) | +4,104 (seed 1: +4,098) | **no** (3 of 5 folds; seed 1: 1 of 5) |
| `cons_d2_dup_rich_…` (superset) | +3,879 (seed 1: +3,825) | no (2 of 5 folds; seed 1: 1 of 5) |
| `fixed2_contrastive_anchor_decision_l2` | +3,787 | yes |
| `closed_c1e2_contrastive_extremity_noisy_speaker` | +3,786 | yes |
| `closed_c0e2_prototype_typicality_bounded_listener` | +3,657 | **no** (all 5 folds) |
| `closed_c0e1_candidate_load_codability_listener` | +2,370 | **no** (all 5 folds) |
| `fixed3_sole_exclusion_shadowing_heuristic` (seed 1; seed 0 +3,149, 1 of 5 folds failed) | +3,294 | yes, at seed 1 |
| `grid_d1_lstsingleton_bool_nocost` (best grid) | +2,327 | yes |

**The two closed theories that finished last** are not in the table below. The entry leads `closed_c0e2` by 889
(SE 151) on all columns, 254 (90) without production and 142 (63) on the choice-only blocks. It leads `closed_c0e1`
by 2,175 (268), 1,459 (242) and 414 (76). Neither fit converged in any fold, so these margins say little about the
theories (`RSA_GRID_CLEAN_REPORT.md` §2 and §4).

**The cloud session's estimate** was +4,461 for the entry on 22 columns, against +3,743 (superset), +3,722
(`closed_c1e2`) and +3,613 (`fixed2`). The official scores are close to those estimates on every theory.

**The entry minus each theory** (nats, unit-clustered SE in parentheses; pooled SEs combine studies as independent):

| | `closed_c0e3` ⚑ | `closed_c1e2` | superset ⚑ | `fixed2` | `fixed3` (seed 1) | control | best grid |
|---|---|---|---|---|---|---|---|
| **all 24 columns** | **+441 (176)** | **+759 (125)** | **+666 (127)** | **+758 (192)** | **+1,251 (385)** | **+327 (81)** | **+2,218 (170)** |
| without production | +127 (145) | +332 (86) | +329 (94) | **−313 (88)** | +371 (354) | +316 (81) | +1,670 (115) |
| choice-only blocks (`E`, `closed`, `s1_fixed`) | **−168 (72)** | +266 (83) | +309 (82) | **−274 (78)** | **−651 (95)** | +265 (79) | +1,410 (101) |
| Mayn & Demberg 2022 | −61 (16) | +21 (9) | +29 (12) | −80 (18) | −127 (21) | +15 (7) | +35 (14) |
| Mayn & Demberg 2023 | −107 (14) | +4 (9) | −8 (11) | +2 (18) | −37 (25) | +2 (7) | −14 (11) |
| Mayn & Demberg 2026 | −50 (18) | −24 (9) | −15 (6) | +31 (38) | +104 (52) | −20 (7) | −2 (8) |
| pragmods, prior manipulated | −3 (19) | +60 (65) | +93 (52) | −32 (18) | −26 (19) | +59 (64) | +101 (50) |
| pragmods, plain | −75 (26) | −6 (24) | −25 (23) | −67 (34) | −73 (40) | −11 (24) | +50 (32) |
| Sikos 2021 | +114 (32) | +101 (29) | +102 (31) | +11 (15) | +17 (9) | +80 (24) | +39 (16) |
| closed chain experiments (9, summed) | −32 (30) | +30 (18) | +23 (30) | −21 (30) | −165 (34) | +73 (17) | +596 (51) |
| closed final | +9 (23) | +14 (14) | +44 (22) | −6 (23) | −91 (29) | +14 (14) | +249 (36) |
| pilot 1 exp 1 (bets) | +124 (48) | −3 (9) | +12 (12) | +33 (19) | +522 (207) | +5 (8) | +90 (36) |
| pilot 1 exp 2 (choices) | −6 (21) | +7 (11) | +6 (18) | +8 (24) | +1 (32) | +6 (12) | +103 (36) |
| stage 1 open exp 1 | −40 (30) | +58 (15) | −1 (32) | −87 (21) | −84 (25) | +38 (11) | +65 (18) |
| stage 1 open exp 2 | +216 (110) | +3 (7) | +2 (22) | +7 (12) | +583 (267) | +1 (6) | +1 (6) |
| stage 1 open exp 3 (production) | +314 (100) | +427 (90) | +337 (85) | +1,071 (171) | +880 (152) | +12 (9) | +548 (125) |
| stage 1 fixed exp 1 / 2 / 3 | +27 / +17 / −8 | +42 / +19 / +4 | +31 / +28 / +6 | −67 / −36 / −8 | −81 / −50 / −123 | +32 / +8 / +12 | +110 / +93 / +155 |

⚑ = flagged as not converged (seed 0, the fit that counts). Against the seed-1 fits of the two flagged theories the
entry's margins are: `closed_c0e3` +447 (180) all, +180 (153) without production, −154 (73) choice-only; the superset
+720 (130), +340 (94), +316 (82) (`second_seed/compare_seeds.json`, per study too). Each study's own cells are in
`challenge/pairwise_differences.json` (§6); the summed row's SE combines its nine studies as independent.

**What the table says:**
- **Against the best other theory.**
  - `closed_c0e3`'s deficit is concentrated in stage 1 open experiment 2 (−216) and the bets (−124). Those are two of
    the studies whose links its stuck chain took with it (`RSA_GRID_CLEAN_REPORT.md` §2 and §4).
  - On the choice-only blocks `closed_c0e3` is ahead by 168.
  - **The 441 margin rests on a fit that is not converged, in exactly those studies.** The second seed tested this.
    Its fit is stuck in fold 2 only (seed 0: folds 0, 2 and 3), yet it scores within 6 nats of seed 0 in total and
    within 47 on any study, and the entry's margin over it is 447 (2.5 SE). So the margin does not come from where
    the stuck chain sits. I count it as positive at about 2.5 SE under either seed; whether that is "clearly
    positive" is the PI's call.
  - The held-out test points the same way as the in-sample margin: on pilot 1's experiment 3 the entry beats
    `closed_c0e3` by 741 (5.2 SE, MAP fits, C4).
- **Against `fixed2` and `fixed3`, the fixed arm's incumbents.**
  - The entry's whole lead comes from the open-ended blocks: production (+1,071 and +880), and for `fixed3` also stage
    1 open experiment 2 and the bets.
  - On the literature, the closed experiments and the fixed chain, both fixed theories beat it.
  - `fixed3`'s weakness on the open blocks is real, not a fitting failure. Its converged seed-1 fit scores −437, −539
    and −490 against plain RSA on the bets, stage 1 open experiment 2 and production, as its converged November fit
    did (−435, −540, −490).
- **Against its control.**
  - The entry is ahead by 327 overall and by 265 on choice-only blocks, about 4 SE either way. Its addition over the
    control (the similar-crowd prior) helps everywhere a little rather than in one place.
  - The control in turn beats `closed_c1e2` by 431.
  - Most of the entry's gain over `closed_c1e2` is the speaker it shares with the control.
- **Mayn & Demberg** (the cloud session never saw 2022 or 2023):
  - Against `closed_c1e2` the entry trails by 24 on 2026 (the cloud estimated 26). It leads by 21 on 2022 and is level
    on 2023 (+4, SE 9). The cloud session expected to trail by a few tens there; it does not.
  - Against `closed_c0e3`, `fixed2` and `fixed3` it trails on 2022 (by 61-127), and against `closed_c0e3` on 2023
    (by 107).

**Halstead volume** (`src/rsa_open/complexity.py`, active code):

| theory | lines | Halstead volume | over plain RSA |
|---|---|---|---|
| plain RSA | 27 | 1,728 | 0 |
| best grid (`grid_d1_lstsingleton_bool`) | 32 | 2,371 | +2,327 |
| **entry** | 44 | **4,188** | **+4,545** |
| `closed_c1e2` (the frontier theory in `CHALLENGE.md`) | 65 | 4,727 | +3,786 |
| control | 53 | 5,232 | +4,218 |
| `fixed2` | 181 | 11,257 | +3,787 |
| `fixed3` | 205 | 13,021 | +3,294 |
| `cons_d2` (superset) | 118 | 13,036 | +3,879 |
| `closed_c0e3` | 224 | 13,838 | +4,104 |

- The other theories that score above `closed_c1e2` (`closed_c0e3`, `cons_d2`, and `fixed2` by 0.6) have about three
  times the entry's Halstead volume.

## C4. The held-out test (open pilot 1, experiment 3)

The PI approved spending it on 2026-12-05.

**The data.**
- The block was built like the other open-campaign blocks: `paradigm_block` from experiment 3's frozen paradigm (sha
  `bade8d7a…`) and the kept people's rows in `data/rsa_shared/`, appended to the fix-B corpus as `pilot1_exp3`.
- 155 of 195 people were kept, giving 4,650 test trials in 30 design units.
- The task is a 0-100 slider rating how well the word fits a probed object (link `ordered_beta`).
- The base blocks were checked to be unchanged.
- **The data are sound.** The mean slider for an object the word rules out is 14, for one of two objects it fits
  about 65. The correlation with a literal listener's probability is 0.54. 10% of answers sit at 0 and 9% at 100.

**The fits.** `scripts/rsa/challenge/transfer.py --only pilot1_exp3 --assign-folds`:
- each theory's parameters fitted by MAP to every other block, then held fixed;
- only the slider link fitted on four folds of the new block, scoring the fifth.
- SEs are clustered on the 30 design units.

| theory | total on the block | entry minus this (SE) | in SE | units where entry is ahead |
|---|---|---|---|---|
| plain RSA | −18,899.0 | −1.2 (4.3) | −0.3 | 13 / 30 |
| `closed_c1e2` | −18,899.5 | −0.6 (1.3) | −0.5 | 14 / 30 |
| best grid (`grid_d1_lstsingleton_bool`) | −18,899.8 | −0.4 (1.3) | −0.3 | 16 / 30 |
| control | −18,900.0 | −0.2 (1.7) | −0.1 | 15 / 30 |
| **entry** | **−18,900.2** | | | |
| `fixed2` | −19,179.6 | +279 (191) | +1.5 | 25 / 30 |
| `cons_d2` | −19,294.7 | +395 (121) | +3.3 | 18 / 30 |
| `fixed3` | −19,414.8 | +515 (123) | +4.2 | 28 / 30 |
| `closed_c0e3` (the clean table's best other theory) | −19,641.3 | +741 (144) | +5.2 | 22 / 30 |

- **The five theories at the top tie to within about 1 nat.** Their trial-level scores differ by about 0.04 nats.
  - On this slider, what separates the leading theories elsewhere does not show.
  - The answers are noisy: the SD within a kind of trial is 22-32 points.
- **The four large theories transfer worse.** The margins over `closed_c0e3`, `fixed3` and the superset are clear
  (3.3-5.2 SE), over `fixed2` not (1.5 SE). `closed_c0e3` was fitted by MAP here, so its stuck chain under NUTS plays
  no part in this number.
  - A possible reason, not checked: they give the probed referent extreme probabilities that the slider does not
    support.
- **The held-out test does not support the claim that the entry captures human reference better than plain RSA.** It
  supports a narrower one: the entry transfers as well as the simplest theories, and better than the four large
  fixed and closed theories, including the one that comes closest to it in-sample.
- **Caveats.** These are MAP fits, not NUTS. The clustering is on design units, not people. The block is now spent.

## C5. Notes for the model that verifies the entry

`HANDOFF_challenge_scoring.md` C5 lists what to check: no display- or study-specific code, no hand-set numbers, one
frozen submission (sha in C1, frozen at b64e6397), the selection over 65 variants on the same folds, and the
asymmetry that the entry was designed with every study and every other theory in view. Two additions from this run:
- **The entry's margin over the best other theory rests on a flagged fit.** That fit is `closed_c0e3`; its stuck
  chain sits in the studies where the margin is made. A second seed was stuck in another fold, but it scored within 6
  nats of the first, and the margin over it is the same (447, 2.5 SE). So the margin does not depend on where the
  chain is stuck. It is 2.5 SE, not more. (On the held-out block the entry beats that theory clearly, C4.)
- **The win is located in the open-ended studies** (production, ratings, bets). On the forced-choice studies the
  fixed arm's theories beat it, and on the one held-out study it ties plain RSA. Since the entry was designed with
  all studies in view, the in-sample pooled score is its most optimistic number. The held-out tie is the cleanest.

## 6. Files

- **Theory jsons, per-trial scores, report and page:** `data/rsa_open/grid/all_studies_clean/`.
- **Committed:**
  - `data/rsa_open/grid/all_studies_clean/challenge/`: `pairwise_differences.json` (the entry's differences in C3 with
    their SEs, pooled, per study and per subset, `fixed3` at seed 1), `heldout_compare.json` (C4's table) and
    `heldout_scores/` (C4's per-trial scores on `pilot1_exp3`, one `.npz` per theory, and each trial's design unit;
    they reproduce `heldout_compare.json`).
  - `data/rsa_open/grid/all_studies_clean/second_seed/`: the seed-1 fits' records, `fixed3`'s seed-0 record, and
    `compare_seeds.json` (both seeds' per-study scores and the entry's margins over each).
  - The scripts: `scripts/rsa/challenge/sherlock/` (README there).
- **On Sherlock only (`$SCRATCH/auto-psych/refits_1203/`):** `fits_clean/` (seed 0), `fits_seed1/`, `fits_counted/`
  (the rule applied, which the committed tables use), `counted_analysis.json` and `clean_analysis.json` (seed 0),
  `se_new.json`, `heldout/`. Not committed: the corpora (`corpus_drop2.json`, `corpus_heldout.json`) and the raw fit
  `.npz` files, which hold the unlicensed trials.
- *Update 2026-12-10:* `refits_1203/` was deleted on 2026-12-09; `counted_analysis.json` and `se_new.json` are in
  `data/rsa_open/grid/all_studies_clean/`, the fits as reported and `corpus_drop2.json` in the Redivis dataset
  `mcfrank.rsa_open_clean_refit_fits:8xhn` (public since 2026-12-10), and the corpus also in
  `data/rsa_open/grid/corpus/` (Mayn & Demberg 2022 and 2023 are CC BY 4.0 since 2026-12-10).
