# The clean refit of the all-studies grid (2026-12-09)

Written by Claude Opus 5.5 from the Sherlock run of `HANDOFF_auto_rsa_refits.md` (R1-R3); not reviewed by a person.
**Exploratory**, like `RSA_GRID_REPORT.md`, which this is written against. Final: the last fit (`closed_c1e3`)
finished on 2026-12-09, not converged. The challenge entry's scoring is in `CHALLENGE_SCORING_REPORT.md`.

**Bottom line.**
- **Convergence: 56 of 67 fits converge now, against 28 of 63 in November.** 32 of the 36 grid fits and 24 of the 31
  seed and discovered fits converge. (The two challenge fits converge too and are not counted here.) That counts
  `fixed3` at its second seed, whose refit converged; the second seed did not fix `closed_c0e3` or `cons_d2` (§2).
- **The 11 failures look different from November's.** In 8 of them one chain of the four is stuck in one or more folds,
  and nearly every parameter is stuck with it: the theory's own and several studies' links. That is not one nuisance
  link. `grid_d0_lstfc_bool` is a two-parameter bimodality. `closed_c0e1` and `closed_c0e2` fail worst: in every
  fold the chains disagree on nearly every parameter (R-hat up to 4.3, bulk ESS 4).
- **No conclusion of `RSA_GRID_REPORT.md` changes.**
  - The best grid theory is the same: depth 1, top-listener singleton prior, Boolean meanings, +2,327 (November
    +2,318).
  - Every axis contrast keeps its sign.
  - The campaigns' leading theories keep their order within a few nats.
- **With `pilot1_exp2` left out, the clean scores equal November's** within 3 nats for each of the 24 theories
  converged in both runs. So fix B changed that one study's column and the fitting, nothing else.
- **New:** all four November timeouts have finished, none converged. `closed_c0e3` (15 hours) scores
  +4,104, above every other seed and discovered theory. `closed_c0e1` (63 hours) and `closed_c0e2` (58 hours) score
  +2,370 and +3,657, from fits that did not converge in any fold. `closed_c1e3` (61 hours) scores +2,967, with one
  chain stuck in three folds.
- **Fits that November's stuck chains had damaged recover.** These include `open3` (+1,774 → +2,114) and the two
  depth-3 shared-singleton grid theories (+1,666 and +1,501 → +2,013 and +2,006). The latter were the one sign of a
  genuine depth failure in November; depth beyond 1 now adds nothing in the converged pairs too.

## 1. What was run

- **Fix B** (`HANDOFF_auto_rsa_refits.md`, R1): every theory refit on the November corpus with open pilot 1
  experiment 2's second (probed rating) measure dropped, keeping its choices (`drop_second: [pilot1_exp2]`).
  - Default settings: grouped 5-fold CV, 4 chains × 1,000 + 1,000, dense mass, target accept 0.9, seed 0.
  - Code `auto-psych-open` b3a5f096. The challenge fits used a separate clone at af896c84; the fitting code is
    identical between the two.
- **Why B, and how it was chosen.** The handoff's pre-set rule was to use fix A (same corpus, warmup 3,000, target
  accept 0.95) if it converged on all three test theories, otherwise B.
  - **The PI chose B on 2026-12-04, before A's third test had finished.** That departs from the rule. The choice was
    made on run time, before any score had been compared.
  - **A's third test then failed.** `grid_d1_shrsingleton_bool_nocost` did not converge in 23.6 hours: in fold 5 one
    chain was stuck on all 32 parameters (R-hat up to 1.59, bulk ESS 7), not only on `pilot1_exp2`'s link. So the
    pre-set rule would also have picked B.
  - B converged on all three tests in 1.0-1.6 hours, against 1.3-3.8 in November.
- **Hardware.** Not all fits ran on the same machines, so results are not bit-identical to a single-machine run.
  - 24 tasks ran on the lab's owner node (`mcfrank`).
  - To finish by Monday, 45 tasks were moved to `normal`, on older sh02 nodes (35) and sh04 nodes (10), with a 2-day
    limit and requeue. That includes both challenge fits.
  - The code and seed are the same (the three second-seed refits ran on the owner node, at seed 1), and nothing ran
    on the preemptible `owners` partition. But floating-point results
    differ across CPU types, so a chain that gets stuck on one machine might not on another.
- **Committed** in `data/rsa_open/grid/all_studies_clean/`:
  - `grid_report.{md,json}` and `grid_viz.html`;
  - one `<theory>.json` per fit, now with every fold's convergence problems and posterior summaries;
  - `per_trial/` (README there): Mayn & Demberg 2022 and 2023 as per-unit sums only. The export check passed: totals
    match the fits to 0.0001 nats, and no unit label looks like a participant id.
  - `second_seed/`: the second-seed records and `compare_seeds.json` (§2); `challenge/`: the entry's pairwise
    differences and the held-out test (`CHALLENGE_SCORING_REPORT.md`).
  - `fixed3` is committed at seed 1 (the report, page, its json and per-trial scores), every other theory at seed 0.
  - *Update 2026-12-10:* Mayn & Demberg 2022 and 2023 are CC BY 4.0 since that day; `per_trial/` was re-exported with
    their trials one by one (same totals), the corpus is in `data/rsa_open/grid/corpus/`, and the fit files are in
    the Redivis dataset `mcfrank.rsa_open_clean_refit_fits:8xhn`, public since that day.

## 2. Convergence

Not converged: a fold above 0.1% divergent transitions, R-hat above 1.05, or bulk ESS below 100.

| | November | clean |
|---|---|---|
| grid | 12 of 36 converged | **32 of 36** |
| seed and discovered | 16 of 27 (4 timed out) | **24 of 31** (`fixed3` at seed 1) |
| flagged in November, converged now | | 32 |
| converged in November, flagged now | | 4 (`closed_c2e3`, `cons_d2`, `grid_d3_shrfc_bool`, `grid_d3_shrfc_graded`) |

**The eleven fits that do not converge** (seed 0; `closed_c0e3` and `cons_d2` also failed at seed 1, below):

| theory | hours (Nov) | failing folds | what is stuck |
|---|---|---|---|
| `closed_c0e1_candidate_load_codability_listener` | 62.6 (timed out) | all 5 | all 38 in every fold; R-hat 2.6-4.3, ESS 4-5 |
| `closed_c0e2_prototype_typicality_bounded_listener` | 57.5 (timed out) | all 5 | all 40 in folds 0-3, 27 in fold 4; R-hat 1.7-4.3, ESS 4-6 |
| `closed_c1e3_feature_surprisal_ensemble_listener` | 61.1 (timed out) | 0, 1, 2 | 33-34 of 34; R-hat 1.6, ESS 7 |
| `closed_c0e3_boundary_avoidable_ambiguity_listener` | 15.2 (timed out) | 0, 2, 3 | 27-33 of 42 parameters |
| `cons_d2_dup_rich_…` (superset) | 6.9 (15.3) | 1, 3 | 23-24 of 41 |
| `closed_c2e3_competition_endpoint_binding_lapse_l2` | 5.1 (11.2) | 0 | 38 of 39; 1,000 of 4,000 transitions divergent |
| `rsa_l2_singleton_feat_color_familiar_l0` | 15.1 (3.0) | 2 | 31 of 32 |
| `grid_d1_lstfc_bool_nocost` | 20.0 (2.6) | 4 | 14 of 28 |
| `grid_d3_shrfc_bool_nocost` | 25.0 (3.3) | 1 | all 28; R-hat 3.13; 754 divergent |
| `grid_d3_shrfc_graded_nocost` | 11.8 (3.3) | all 5 | all 28; about 1,000 divergent in each |
| `grid_d0_lstfc_bool_nocost` | 1.4 (2.0) | all 5 | only `lapse@s1_fixed` and `temperature@s1_fixed`, R-hat 1.53 |

- **R-hat ≈ 1.53-1.6 with bulk ESS 7** is the signature of one chain of four sitting somewhere else. With 1,000
  divergent transitions in a fold, that chain diverges on every step.
- **R-hat near 4 with ESS 4** (`closed_c0e1`, `closed_c0e2`) means the four chains sit in different places, not one
  chain apart from three. Nothing in those fits is identified. They are the slowest fits of the run, near three days.
- **In the next eight, the stuck chain takes almost everything with it:**
  - the theory's own parameters (`alpha`, and e.g. `c_avoid`, `lambda_sim`);
  - links in several blocks: `lapse@E`, `lapse@closed`, `kappa@pilot1_exp1`, `center@s1_open_exp2`.
  - That is the same failure as fix A's third test. So the November diagnosis (one stuck nuisance link in
    `pilot1_exp2`) was true of what it examined, but it is not the only way these fits fail.
- **`grid_d0_lstfc_bool_nocost`** looks like a genuine second mode in two parameters of one block. It is the same in
  every fold and fits in 1.4 hours.
- **What a failure costs in score varies:**
  - `fixed3`'s stuck seed-0 fit scored 145 nats below its converged seed-1 fit, spread over many columns (none more
    than 31). `cons_d2` scores within 19 nats of its converged November fit on every column (40 in total without
    `pilot1_exp2`).
  - `grid_d3_shrfc_graded` loses 316 nats in total against its converged November fit, with column swings up to
    213. `grid_d3_shrfc_bool` moves up to 77 on a column.
  - Treat the flagged scores as lower bounds of unknown tightness.
- **Second seed.** The handoff says to report a failing fit's problems and stop; the PI then asked (2026-12-07) for
  second-seed refits of `closed_c0e3`, `fixed3` and `cons_d2` (sampler seed 1, the same folds and everything else).
  `closed_c0e1` and `closed_c0e2`, whose chains disagree everywhere, were not refit. Which fit counts was fixed before
  any result existed: the seed-1 fit if it converges in all five folds, otherwise both are reported and seed 0's
  scores stay (`CHALLENGE_SCORING_REPORT.md`, above C1).

  | theory | seed 0: folds failing, hours, score | seed 1: folds failing, hours, score | counts |
  |---|---|---|---|
  | `fixed3` | 3; 22.9 h; +3,149 | **none**; 1.5 h; **+3,294** | seed 1 |
  | `closed_c0e3` | 0, 2, 3; 15.2 h; +4,104 | 2; 5.9 h; +4,098 | seed 0 |
  | `cons_d2` | 1, 3; 6.9 h; +3,879 | 0 (all 41 parameters); 23.9 h; +3,825 | seed 0 |

  - **`fixed3` converges at seed 1, in 1.5 hours.** Without `pilot1_exp2` it scores +3,098, the same as its converged
    November fit (+3,098). So seed 0's stuck chain cost it 145 nats.
  - **`closed_c0e3` and `cons_d2` get stuck again, in other folds.** Every fold of `cons_d2` converged at one seed or
    the other; fold 2 of `closed_c0e3` failed at both. A stuck chain looks like chance at the start of sampling on
    these larger theories, not a fold that cannot be fitted (except perhaps `closed_c0e3`'s fold 2).
  - **The two seeds' scores barely differ:** 6 nats in total for `closed_c0e3` and 55 for `cons_d2`, most of it on
    production (`s1_open_exp3`: +47 and −43). Whichever fold the stuck chain sits in, the score moves little.
  - Per-study scores of both seeds: `data/rsa_open/grid/all_studies_clean/second_seed/compare_seeds.json`; the
    seed-1 fits' records are in `second_seed/seed1/`, `fixed3`'s seed-0 record in `second_seed/seed0/`.

## 3. What changed and what did not

**The table** (over plain RSA, `grid_d1_nosal_bool_nocost`; all 24 study columns; ⚑ = flagged now).

| theory | clean | without `pilot1_exp2` | November | November without `pilot1_exp2` |
|---|---|---|---|---|
| `closed_c0e3_boundary_avoidable_ambiguity_listener` ⚑ | **+4,104** | +3,901 | timed out | |
| `cons_d2_dup_rich_…` ⚑ | +3,879 | +3,688 | +3,824 | +3,648 |
| `fixed2_contrastive_anchor_decision_l2` | +3,787 | +3,598 | +3,792 | +3,597 |
| `closed_c1e2_contrastive_extremity_noisy_speaker` | +3,786 | +3,597 | +3,799 | +3,596 |
| `closed_c0e2_prototype_typicality_bounded_listener` ⚑ | +3,657 | +3,480 | timed out | |
| `cons_dup_sur_red_asp_int_comp_bind` | +3,626 | +3,430 | +3,645 | +3,460 |
| `fixed1_prototype_tier_confusion_l2` | +3,389 | +3,189 | +3,397 | +3,188 |
| `fixed3_sole_exclusion_shadowing_heuristic` (seed 1) | +3,294 | +3,098 | +3,224 | +3,098 |
| `closed_c1e1_softmax_belief_listener` | +3,278 | +3,104 | +3,288 | +3,103 |
| `pilot1_e2_attentional_buffer_anchor_sampling` | +3,014 | +2,742 | +3,053 | +2,742 |
| `closed_c1e3_feature_surprisal_ensemble_listener` ⚑ | +2,967 | +2,784 | timed out | |
| **`grid_d1_lstsingleton_bool_nocost` (best grid)** | **+2,327** | +2,234 | +2,318 | +2,233 |
| `open3_complexity_gated_retrieval_decision_l2` | +2,114 | +1,938 | +1,774 | +1,638 |
| `grid_d3_shrsingleton_bool_nocost` | +2,013 | +1,917 | +1,666 | +1,646 |
| `grid_d3_shrsingleton_graded_nocost` | +2,006 | +1,910 | +1,501 | +1,442 |
| `closed_c0e1_candidate_load_codability_listener` ⚑ | +2,370 | +2,241 | timed out | |
| `closed_c2e1`, `c2e2`, `c2e3` | −9,702 to −10,811 | | −10,335 to −10,962 | |

The challenge entry (+4,545) and its control (+4,218) are in `CHALLENGE_SCORING_REPORT.md`.

- **Order.**
  - `cons_d2`, `fixed2` and `closed_c1e2` stay within 93 nats of each other. `fixed2` and `closed_c1e2` are 0.6
    apart, as in November (6 apart).
  - `closed_c0e3` enters at the top of the seed and discovered theories, ahead of `cons_d2` by 225.
  - `fixed3` (seed 1) is 16 above `closed_c1e1`; in November it was 64 below.
  - `open3` passes most of the grid's singleton theories.
- **Theories converged in both runs agree** with `pilot1_exp2` left out, to within 3 nats (24 theories). The changes larger than
  that are all in theories flagged in one of the two runs. So November's flagged scores were biased low by up to
  500 nats where its fits had failed (`open3`, the depth-3 shared-singleton theories).
- **Closed chain 2** still loses 13,000-14,000 nats on open pilot 1's bets and nothing comparable elsewhere.

**The axes** (grid pairs that differ only on the named axis, depth-0 pairs excluded except for depth, as in November).

| contrast | pairs | clean mean | wins | converged pairs: n, mean | November mean (converged pairs) |
|---|---|---|---|---|---|
| depth 1 − 0 | 6 | +2,217 | 4/6 | 5: +1,962 | +2,229 (3: +3,216) |
| depth 2 − 1 | 10 | −50 | 2/10 | 9: −55 | −59 (1: +3) |
| depth 3 − 2 | 10 | −38 | 4/10 | 8: −15 | −84 (2: +1) |
| singleton − none, top listener | 6 | +2,164 | 6/6 | 6: +2,164 | +2,139 (1: +2,318) |
| singleton − none, shared | 6 | +2,091 | 6/6 | 6: +2,091 | +1,940 (0) |
| feature count − none, top / shared | 6 / 6 | +413 / +372 | 6/6, 6/6 | 5: +418 / 4: +415 | +417 / +422 (0) |
| singleton − feature count | 12 | +1,735 | 12/12 | 9: +1,707 | +1,620 (0) |
| shared − top-listener salience | 12 | −57 | 4/12 | 9: −48 | −97 (1: +0) |
| graded − Boolean, depth 1 | 5 | −96 | 0/5 | 4: −120 | −103 (0) |
| graded − Boolean, depth 2 / 3 | 5 / 5 | −22 / −75 | 2/5, 1/5 | 5: −22 / 4: −6 | −30 / −29 |
| (graded − Boolean, depth 0) | 3 | +4,210 | 3/3 | 2: +4,568 | +4,237 (0) |

- **Every contrast keeps its sign.** Now most rows rest on converged pairs, where in November almost none did.
- **Depth beyond 1:** −55 (9 converged pairs) and −15 (8). That is a small, consistent cost for the extra parameter
  rather than a fitting failure.
- **Whether salience is shared** now reads as a small cost, about −50 in converged pairs. November had called it no
  difference, on one pair.
- **Graded meanings hurt a depth-1 listener** in all 5 pairs, by about 100 nats.

**Each study's best theory** (the challenge entry left out; it is best on Sikos 2021, by 11 over `fixed2`, and
trails `closed_c0e2` on `closed_c1e1` by 0.1).

| study | best | over plain RSA | November's best | best grid (clean) |
|---|---|---|---|---|
| Mayn & Demberg 2022 | `fixed3` | +225 | `fixed3` | d2, top singleton, Boolean, +69 |
| Mayn & Demberg 2023 | `closed_c0e3` ⚑ | +109 | `open1` | d3, top singleton, Boolean, +19 |
| Mayn & Demberg 2026 | `closed_c0e3` ⚑ | +131 | `closed_c1e2` | d2, top singleton, Boolean, +85 |
| pragmods, plain | `closed_c0e3` ⚑ | +178 | `fixed3` | `grid_d3_shrfc_graded` ⚑, +108 |
| pragmods, prior manipulated | `pilot1_e2` | +159 | `pilot1_e2` | d1, shared singleton, Boolean, +10 |
| Sikos 2021 | `fixed2` | +319 | `fixed2` | d2, top singleton, Boolean, +317 |
| closed chain experiments (9) | `fixed3` on 7, `cons_dup` and `closed_c0e2` ⚑ on one each | +112 to +182 | `fixed3` on 8 | depths 0-1 singleton, +48 to +101 |
| closed final | `fixed3` | +848 | `fixed3` | d1, top singleton, Boolean, +508 |
| pilot 1 exp 1 (bets) | `closed_c1e3` ⚑ (`pilot1_e1` +255) | +259 | `pilot1_e1` | `grid_d3_shrfc_graded` ⚑, +253 |
| pilot 1 exp 2 (choices only now) | `pilot1_e2` | +272 | `pilot1_e2` | d1, top singleton, graded, +97 |
| stage 1 open exp 1 | `open3` | +247 | `open1` | d0, top singleton, graded, +40 |
| stage 1 open exp 2 | a grid theory (d0, top singleton, graded) | +57 | a grid theory | the same |
| stage 1 open exp 3 (production) | `open3` | +439 | `open3` | d0, no salience (literal listener), +346 |
| stage 1 fixed exp 1-3 | `fixed3` | +365 to +483 | `fixed3` | d0, top singleton, graded, +208 to +325 |

- **`fixed3` is still the best theory on 12 of the 24 columns** (14 in November).
- **`closed_c0e3` takes Mayn & Demberg 2023 and 2026 and pragmods plain.**
- **The grid's best on pragmods and on the bets is a flagged fit** (`grid_d3_shrfc_graded`), whose stuck chain lifts
  those columns while sinking others. Read those two cells with care.

## 4. The four closed theories that timed out in November

| theory | clean |
|---|---|
| `closed_c0e3_boundary_avoidable_ambiguity_listener` | finished in 15.2 h, **not converged** (3 of 5 folds); +4,104 |
| `closed_c0e1_candidate_load_codability_listener` | finished in 62.6 h, **not converged** (all 5 folds); +2,370 |
| `closed_c0e2_prototype_typicality_bounded_listener` | finished in 57.5 h, **not converged** (all 5 folds); +3,657 |
| `closed_c1e3_feature_surprisal_ensemble_listener` | finished in 61.1 h, **not converged** (3 of 5 folds); +2,967 |

`closed_c0e3`'s score is the highest of any seed or discovered theory, but its fit is flagged in three folds.
- It wins on Mayn & Demberg 2022, 2023 and 2026 and on both pragmods columns (by 27-111 over `closed_c1e2`).
- It loses on stage 1 open experiment 2 (−173 against plain RSA) and the bets (−39).
- Its stuck parameters include those two studies' links. Whether those losses are real or the stuck chain's cannot
  be told from this fit.

`closed_c0e1` and `closed_c0e2` finished within the 7-day limit but are not fitted in any useful sense: every
fold's chains disagree. Their scores are in the table in §3 for completeness and should not be read as the
theories' standing. `closed_c0e2` is nominally best on `closed_c1e1`, by 1.4 over `fixed2`.

`closed_c1e3` finished within the 7-day limit (61 hours on 8 CPUs), with one chain of four stuck in folds 0-2 on
nearly every parameter; folds 3 and 4 converged. It scores +2,967, 13th of the 69 fits. It loses to plain RSA on all
three Mayn & Demberg columns (−56, −176, −180), which may be the stuck chain's, and it is nominally best on the bets
(`pilot1_exp1`, +259, 4 over `pilot1_e1`).

## 5. What `pilot1_exp2` contributes with only its choices

- **With choices only, the leading theories gain 170-200 nats over plain RSA on `pilot1_exp2`.** That is about what
  they gained in November with both measures (175-210). The best grid theory gains 94 (November 85). `pilot1_e2`
  is still best there, +272 (November +311).
- **So the probed rating added little that separates the theories.** Its main effect was on fitting: its link was
  where November's diagnosed stuck chains sat. Dropping it fixed most fits, but §2 shows the stuck chain also
  appears without it.
- **The column still ranks theories much as the rest of the corpus does.** Leaving it out reorders nothing at the
  top (§3).

## 6. Time

Fit hours from each theory's json.

| set | n | clean, all: min / median / max | clean, converged only: median / max | November: min / median / max |
|---|---|---|---|---|
| grid, depth 0 | 6 | 1.1 / 1.3 / 3.1 | 1.3 / 3.1 | 1.3 / 1.9 / 2.1 |
| grid, depth 1 | 10 | 2.3 / 2.9 / 20.0 | 2.5 / 3.8 | 1.5 / 3.0 / 14.4 |
| grid, depth 2 | 10 | 2.7 / 2.9 / 4.2 | 2.9 / 4.2 | 1.8 / 2.7 / 15.5 |
| grid, depth 3 | 10 | 1.7 / 3.0 / 25.0 | 2.8 / 4.2 | 1.9 / 3.3 / 31.9 |
| seed and discovered | 31 | 1.1 / 2.8 / 62.6 | 2.2 / 6.1 | 1.3 / 4.0 / 33.3 |

- **No converged fit took longer than 6.1 hours** (`closed_c2e2`). Every fit over 6.1 hours is flagged.
- **For theories converged in both runs, the clean fit took a median 0.81 of November's time** (24 theories).
- Run time is still the cheapest early warning of a stuck chain. Four of the eleven flagged fits ran 3.6-7.7 times their
  November time, and `fixed3`'s stuck seed-0 fit 12 times (its converged seed-1 fit took 1.5 hours, November 1.9).
  `closed_c0e1`, `closed_c0e2` and `closed_c1e3` ran 58-63 hours (November stopped them at 48). `cons_d2`'s stuck seed-1 fit took 3.5
  times its seed-0 time. Four flagged fits (`cons_d2` and `closed_c0e3` at seed 0, `closed_c2e3`, `grid_d0_lstfc_bool`)
  do not show it.
- The challenge entry took 1.6 hours, its control 2.4.
