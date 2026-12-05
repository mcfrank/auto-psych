# The challenge: one hand-written theory against the table (2026-12-05)

Written by Claude (cloud session); not reviewed by a person. **Every score here is a local estimate.** The official
score needs the complete corpus on Sherlock (`HANDOFF_challenge_scoring.md`).

## 1. What was asked, and where it stands

The PI's challenge (2026-12-04, 8 pm Pacific, with a deadline of 7 am the next morning): write one memo program that
captures the full pattern of data better than every theory in the all-studies table, with less Halstead complexity,
using everything known from the other theories, the grid and the literature. No cheating; another model will verify.

**The entry** is `data/rsa_open/challenge/submission/challenge_similar_crowd_noisy_speaker.py`: 44 lines of active
code, 7 parameters, Halstead volume 4,188, no hand-set numbers. It passes the open arm's gates (code gate, theory
shape, hand-set numbers, listener and speaker contracts on 220 displays; `scripts/rsa/challenge/check_submission.py`).

**The estimate.** On the 22 study columns this repository may hold (100,515 of the corpus's 123,153 trials), with
the official folds:

| | gain over plain RSA | Halstead volume | parameters |
|---|---:|---:|---:|
| the entry, local cross-validation with NUTS | +4,461 | 4,188 | 7 |
| the entry, local cross-validation with quick MAP fits | +4,452 | | |
| consolidation superset (official, same 22 columns) | +3,743 | 13,036 | 15 |
| closed chain 1, experiment 2 (the frontier theory; official) | +3,722 | 4,727 | 9 |
| fixed chain, experiment 2 (official; flagged as not converged) | +3,613 | 11,257 | 2 |

The entry is ahead of the best other theory by about 718 (5.6 unit-clustered SEs) and has 11% less Halstead
volume than the frontier theory. Gain is summed out-of-fold log probability minus plain RSA's (the grid's depth 1,
no salience, Boolean meanings).

**What is not established.**
- The two studies the cloud session may not hold, Mayn & Demberg 2022 and 2023 (22,638 trials), are unseen. On
  Mayn & Demberg 2026, the same game, the entry trails the closed theory by 26. On those two studies together the
  leading theories gain between +77 (closed c1e2) and +266 (fixed3) over plain RSA, with the superset at +82 and
  fixed2 at +179. If the entry gained nothing there it would still lead, but its score there is a guess.
- The official fit may not converge, or may differ from the local one. The local NUTS run used 500 + 500 iterations
  per chain; Sherlock uses more.
- **The comparison is not symmetric.** Every other theory was designed on part of the corpus (one chain's
  experiments, and for some the literature), so most of its score here is on data its authors never saw. The entry
  was designed with all 22 study columns,
  every other theory's code and every other theory's per-study scores in view, and it is the survivor of 61 variants
  compared on the same folds. Cross-validation guards its seven parameters, not that search. Section 6 shows that
  the parameters carry to blocks they were not fitted on, which is part of the worry; nothing here can test the
  search itself. The handoff proposes the one clean test left (open pilot 1's experiment 3, never modelled and not
  read here).

## 2. The theory

In plain words, three parts.

**A speaker who avoids words that a similar crowd shares.** To refer to an object, the speaker scores each word that
is true of it by its *crowd*: the objects the word is true of, each counted by how similar it is to the target,
`exp(-blur * d)`, where `d` is the number of words on which the two objects differ. The target counts fully (so the
crowd is at least 1); a twin counts fully; an object that differs on four words counts 0.38. The word's fit is
the crowd to the power `-alpha`, and the speaker picks a word in proportion to fit. With probability `noise` the
speaker instead says any word that is true of the object, each equally often.

**A listener who inverts that speaker from a salience prior.** Hearing a word, the listener applies Bayes' rule to
that speaker. Before any word, objects differ in salience:
- an object with no identical twin stands out (`w_singleton`);
- so does an object that differs from the others on more words (`w_distinct`, per word of mean difference);
- when the features are framed as good or bad ("favourite", "least favourite"), choices move toward or away from
  objects with more of them (`w_valence`).

**With no word heard, the richest object draws choices as well.** On trials where the word is hidden, the same
salience decides, plus a pull toward the object with the most features (`w_richest`). Once a word is heard that pull
is gone.

The speaker that production data are scored on is the same speaker the listener inverts.

**Fitted values** (MAP on all local data; the NUTS posterior means agree, section 6):

| parameter | value | reading |
|---|---:|---|
| `alpha` | 5.4 | a word shared by a crowd of 2 is 42 times less fitting than a word of the target alone |
| `noise` | 0.43 | 43% of utterances are a true word picked without regard to the crowd |
| `blur` | 0.24 | an object one word away counts 0.79 of a competitor; four words away, 0.38 |
| `w_singleton` | 0.92 | 2.5 times the odds for an object without a twin |
| `w_distinct` | 0.64 | 1.9 times the odds per word of mean difference from the other objects |
| `w_richest` | 0.86 | 2.4 times the odds for the richest object, on no-word trials only |
| `w_valence` | 1.07 | 2.9 times the odds per feature under a "favourite" framing |

**Where each part came from.**
- The core is the closed campaign's `contrastive_extremity_noisy_speaker` (chain 1, experiment 2), found by that
  campaign's agents: a speaker who counts similar competitors, transmission noise, and a prior with a singleton and a
  distinctiveness term. The entry is that theory rewritten and cut. Gone are its extremity, colour and
  familiarization terms and its per-feature richness on word trials.
- From the fixed chain's theories: the idea that salience with no word differs from salience under a word. Their
  case structure (feature-count "tiers", clones, a special mass for the one object a word is false of) was left out
  on purpose.
- From a seed theory: the framing (valence) term.
- New here: richness as "the richest object" on no-word trials only; noise as a chance of any true word; the crowd
  floored at the target itself; distinctiveness as a mean; and the speaker exposed, so production data are scored on
  it.

## 3. Scores

**All theories with the same quick scorer** (`scripts/rsa/challenge/fastcv.py`: the campaign's likelihood, the
official folds, each fold fitted by MAP, not NUTS). For theories that converged officially, this scorer's totals are
within 15 of the official ones on the same 22 columns.

| theory | parameters | Halstead | gain | literature | closed | bets | choice + rating | open exp 1 | open exp 2 | production | fixed chain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **the entry** | 7 | 4,188 | **+4,452** | +656 | +1,938 | +87 | +205 | +77 | +41 | +418 | +1,030 |
| control: closed c1e2 with its own speaker | 9 | 5,232 | **+4,145** | +549 | +1,854 | +83 | +195 | +39 | +38 | +408 | +979 |
| control: fixed2 with its own speaker | 2 | 12,582 | **+3,758** | +730 | +1,979 | +53 | +194 | +164 | +34 | -536 | +1,141 |
| consolidation superset | 15 | 13,036 | **+3,751** | +475 | +1,871 | +76 | +172 | +82 | +32 | +80 | +963 |
| closed c1e2 (the frontier theory) | 9 | 4,727 | **+3,736** | +525 | +1,894 | +92 | +194 | +19 | +37 | +10 | +966 |
| fixed chain, experiment 2 (fixed2) | 2 | 11,257 | **+3,610** | +701 | +1,967 | +52 | +194 | +165 | +34 | -646 | +1,143 |
| fixed chain, experiment 1 | 2 | 7,441 | **+3,305** | +539 | +1,889 | +42 | +202 | +161 | +40 | -619 | +1,051 |
| fixed chain, experiment 3 (fixed3) | 1 | 13,021 | **+2,952** | +639 | +2,190 | -435 | +118 | +161 | -545 | -455 | +1,279 |
| best grid theory | | | **+2,229** | +456 | +1,100 | -5 | +79 | +18 | +40 | -136 | +677 |
| open chain, experiment 3 (open3) | 2 | 8,171 | **+1,881** | +542 | +914 | -753 | +169 | +240 | -432 | +470 | +732 |

Columns are the corpus's blocks: the literature (pragmods, Sikos et al. 2021, Mayn & Demberg 2026), the closed
campaign's ten experiments, open pilot 1's experiment 1 (bets) and 2 (a choice then a rating), the open chain's
experiments 1 (a choice then a rating), 2 (two ratings) and 3 (production), and the fixed chain's three experiments
(choices).

**The entry against the official per-trial scores, by study** (the entry's scores from the local NUTS
cross-validation; in brackets, the difference in unit-clustered SEs):

| study | trials | plain RSA | best grid theory | closed c1e2 | superset | fixed2 | fixed3 | open3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pragmods_trials | 5390 | +104 (+2.7) | +50 (+1.6) | -5 (-0.2) | -23 (-1.0) | -65 (-1.9) | -72 (-1.8) | -45 (-1.3) |
| pragmods_prior | 1313 | +110 (+2.2) | +101 (+2.0) | +61 (+0.9) | +93 (+1.8) | -32 (-1.8) | -26 (-1.4) | +96 (+2.4) |
| mayn_demberg_2026 | 16764 | +79 (+2.3) | -4 (-0.4) | -26 (-2.8) | -17 (-2.4) | +29 (+0.8) | +101 (+1.9) | +1 (+0.1) |
| sikos_2021 | 4482 | +327 (+3.8) | +37 (+2.4) | +99 (+3.5) | +104 (+3.3) | +9 (+0.6) | +15 (+1.6) | +56 (+2.4) |
| closed_c0e1 | 2405 | +147 (+4.1) | +59 (+3.6) | +3 (+0.6) | +3 (+0.4) | -2 (-0.3) | -24 (-2.1) | +82 (+4.0) |
| closed_c0e2 | 2509 | +143 (+4.3) | +61 (+3.9) | +0 (+0.1) | +1 (+0.1) | +6 (+0.5) | +1 (+0.0) | +84 (+4.8) |
| closed_c0e3 | 2405 | +105 (+3.9) | +39 (+2.8) | +1 (+0.1) | -6 (-0.4) | -17 (-1.6) | -36 (-3.2) | +74 (+4.2) |
| closed_c1e1 | 2457 | +112 (+3.4) | +66 (+3.3) | +4 (+0.8) | +11 (+1.3) | +2 (+0.2) | +1 (+0.1) | +90 (+4.3) |
| closed_c1e2 | 2145 | +146 (+4.6) | +74 (+4.6) | -1 (-0.2) | -1 (-0.2) | -0 (-0.0) | -23 (-1.9) | +98 (+4.9) |
| closed_c1e3 | 2509 | +168 (+5.3) | +102 (+5.5) | +4 (+0.6) | -12 (-1.2) | -4 (-0.3) | -14 (-1.0) | +89 (+4.6) |
| closed_c2e1 | 2314 | +126 (+4.0) | +70 (+3.8) | +10 (+1.5) | +14 (+1.3) | -5 (-0.5) | -22 (-3.0) | +73 (+3.5) |
| closed_c2e2 | 2353 | +151 (+4.6) | +75 (+4.4) | +6 (+0.9) | +13 (+1.2) | +6 (+0.7) | -22 (-1.4) | +95 (+4.4) |
| closed_c2e3 | 2470 | +113 (+4.1) | +50 (+3.4) | +5 (+0.8) | +3 (+0.3) | -6 (-0.8) | -25 (-3.2) | +80 (+3.9) |
| closed_final | 14404 | +757 (+8.7) | +250 (+7.0) | +14 (+1.0) | +50 (+2.3) | -6 (-0.3) | -90 (-3.1) | +306 (+6.3) |
| pilot1_exp1 | 2952 | +88 (+2.5) | +92 (+2.6) | -2 (-0.2) | +15 (+1.3) | +36 (+1.9) | +523 (+2.5) | +859 (+5.8) |
| pilot1_exp2 | 4530 | +212 (+3.4) | +127 (+3.1) | +9 (+0.8) | +36 (+1.4) | +16 (+0.6) | +85 (+1.4) | +77 (+1.4) |
| s1_open_exp1 | 4750 | +82 (+2.6) | +63 (+3.4) | +58 (+3.9) | -3 (-0.1) | -88 (-4.1) | -85 (-3.4) | -115 (-2.6) |
| s1_open_exp2 | 3925 | +44 (+2.0) | +1 (+0.2) | +3 (+0.4) | +6 (+0.3) | +7 (+0.6) | +584 (+2.2) | +489 (+2.7) |
| s1_open_exp3 | 6840 | +390 (+4.4) | +547 (+4.4) | +424 (+4.7) | +355 (+4.1) | +1068 (+6.3) | +879 (+5.8) | -37 (-2.0) |
| s1_fixed_exp1 | 4602 | +283 (+5.3) | +110 (+4.2) | +42 (+2.9) | +36 (+1.6) | -67 (-6.0) | -81 (-4.3) | +111 (+3.9) |
| s1_fixed_exp2 | 4394 | +411 (+6.1) | +95 (+3.6) | +21 (+1.5) | +33 (+1.9) | -34 (-2.2) | -48 (-2.3) | +167 (+5.0) |
| s1_fixed_exp3 | 4602 | +363 (+4.6) | +158 (+5.5) | +7 (+1.0) | +7 (+0.5) | -6 (-0.3) | -120 (-6.1) | +196 (+5.0) |
| **all 22** | 100515 | **+4461 (+18.7)** | **+2223 (+13.1)** | **+739 (+5.9)** | **+718 (+5.6)** | **+847 (+4.4)** | **+1502 (+3.9)** | **+2925 (+10.9)** |

## 4. What each part buys

Each row removes one part from the entry and refits (quick scorer; SE clustered by unit).

| removed | parameters left | change | in SEs | where the loss falls |
|---|---:|---:|---:|---|
| the pull toward the richest object | 6 | -742 | 9.1 | closed -526, fixed chain -107, bets -91 |
| the singleton term | 6 | -709 | 9.6 | closed -321, fixed chain -156, literature -125 |
| the distinctiveness term | 6 | -581 | 9.9 | fixed chain -222, closed -184, open exp 1 -79 |
| the speaker's noise | 6 | -240 | 5.6 | production -89, literature -49, fixed chain -47 |
| the framing term | 6 | -92 | 1.6 | literature -89 (one pragmods experiment) |
| similarity (every competitor counts fully) | 6 | -90 | 4.1 | closed -58 |

**The framing term is borderline**: 92 points from one experiment, 1.6 SE. It stays because that experiment
manipulates framing and nothing else in the theory can respond to it; without it the entry has 6 parameters, Halstead
volume 4,085 and a gain of +4,360.

**Tried and left out** (all in `data/rsa_open/challenge/VARIANTS.md`):

| addition | change | why it is out |
|---|---:|---|
| a separate rationality and blur for the speaker people are (v112) | +78 (2.8 SE) | two more parameters; see section 5 |
| a familiarization (base-rate) term | +18 (0.5 SE) | real, but carried by a dozen displays |
| a discount for identical twins once a word is heard | +21 (1.7 SE) | small |
| a pull toward the barest object on no-word trials | +1 | studies disagree (section 5) |
| per-feature richness beside the richest-object pull | +0 | redundant |
| recursion to depth 2 | -46 | worse |
| the closed theory's extremity term | +7 | small |
| a listener who sometimes reads a word as "the one without it" (v20, v21) | +27 to +30 | cannot hold across response formats (section 5) |
| a speaker who sometimes uses a word for the one object without it (v10) | -79 | worse |

## 5. Where the margin comes from, and where the entry loses

**Most of the margin over the closed theory is production.** The closed theory never exposed a speaker, so production
trials are scored on its listener reversed and it gains 10 there; the entry gains 418. The control row gives the
closed theory its own speaker: it then gains 408 on production and 4,145 in all. **Against that control the entry is
ahead by 307 (3.8 SE) with 20% less Halstead volume and two fewer parameters.** That is the fair size of the
improvement over the closed campaign's best theory: literature +106, closed +84, fixed chain +51, open exp 1 +38.

**The fixed chain's theories still describe choices better.** Without the production block, fixed2 is ahead of the
entry by 223, and on the three choice-only blocks fixed3 is ahead by 483. Three things carry that:
1. **Picks of the one object a word is false of.** When a word is false of exactly one object, people in the live
   studies choose that object 3% to 11% of the time, against 1% to 2% for an object when the word is false of
   several. (In the literature it is 8% when that object is also the poorest, 2% to 4% otherwise.) The fixed chain's
   theories give that object a small mass of its own. The entry has nothing for it and its lapse rate absorbs it,
   which costs on every unambiguous trial of the same study.
2. A base-rate term for the pragmods familiarization experiments, which the entry dropped.
3. Case structure for feature-count "tiers" and clones (Halstead volumes of 11,000 to 13,000).

They lose it elsewhere: fixed3 collapses on bets (-435) and on ratings (-545), and none of them has a speaker that
describes production. **Given its own speaker, fixed2 still scores -536 on production** (the second control row):
the speaker its listener reasons about is not how people speak. The entry's speaker and the closed theory's are.

**Why the entry has no mass for the one false object.** It was tried (v20, v21: +27 to +30). The effect is there
in bets as well as choices: such an object gets 4.3% of the points, against 0.8% when the word is false of several.
(Ratings do not show it: a false object is rated 1.6 to 1.9 of 7 where the instructions say to rate it 1, and about
3 where they do not, whether it is the only one or not.) But the harness's links raise the listener's whole
distribution to a power (a temperature) before anything else, and that power is about 1 for choices and about 0.25
for bets and ratings. A mass that gives 5% of choices gives far too much on bets and ratings; a mass that suits bets
vanishes on choices. The ratio of two log-odds is the same under any power, so no single mass serves both. fixed2
avoids the clash because its mass applies only when the false object is also the poorest object, which is never the
case for the one false object in the bets data; fixed3's mass is less conditional and it collapses. **A link with a
mixture (some responses go to the odd one out,
whatever the temperature) would let one theory carry the effect across formats.** That is a finding about the links
more than about the theories, and it bounds what any theory can gain on the choice blocks.

**Studies disagree about the barest object.** With no word, the open chain's experiment 1 and the fixed chain's
experiment 1 show a strong pull toward the object with the fewest features (48% and 42% of choices against 33% and
32% by chance); the closed campaign's ten experiments show the opposite (32% against 43%). The same display drew 51%
for its barest object in one study and 26% in another. No single weight fits both, and the entry has none.

**Listeners assume a sharper speaker than speakers are.** Fitted to listener data alone, the speaker has `alpha` 9.0
and `blur` 0.75; production data want `alpha` 4.0 and `blur` 0.10. The entry uses one speaker for both (`alpha` 5.4).
Splitting them is worth +78 (2.8 SE) for two parameters and was left out; it is the most promising next step.

**Mayn & Demberg 2026** is the one study where the entry trails the closed theory (-26, 2.8 SE) and the superset
(-17). The distinctiveness prior moves a little mass toward the competitor on their displays.

## 6. Checks

**Convergence.** The official procedure run locally (`scripts/rsa/challenge/nuts_cv.py`: the campaign's model, the
official folds, 4 chains, dense mass matrix, 500 + 500 iterations, target acceptance 0.9; 87 minutes on 4 cores).
**Every fold converged** by the campaign's rule (divergent transitions in at most 0.1% of draws, R-hat at most 1.05,
bulk ESS at least 100). The largest R-hat over all parameters (theory and links) and the smallest bulk ESS, with the
posterior means of the theory's parameters:

| fold | converged | largest R-hat | smallest bulk ESS | minutes | `alpha` | `noise` | `blur` | `w_singleton` | `w_distinct` | `w_richest` | `w_valence` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | yes | 1.01 | 2058 | 16 | 5.17 | 0.45 | 0.23 | 0.95 | 0.61 | 0.85 | 1.10 |
| 1 | yes | 1.00 | 2079 | 18 | 5.58 | 0.43 | 0.26 | 0.92 | 0.63 | 0.87 | 0.88 |
| 2 | yes | 1.00 | 2601 | 18 | 5.78 | 0.45 | 0.25 | 0.89 | 0.62 | 0.86 | 1.08 |
| 3 | yes | 1.00 | 2753 | 17 | 5.19 | 0.42 | 0.24 | 0.93 | 0.65 | 0.85 | 1.08 |
| 4 | yes | 1.00 | 2492 | 18 | 5.28 | 0.41 | 0.23 | 0.92 | 0.69 | 0.87 | 1.26 |

The posterior means agree across folds and with the MAP values of section 2. `w_valence` moves most (0.88 to 1.26):
it rests on one pragmods experiment, so it depends on which of that experiment's units a fold holds out.

**The quick scorer against NUTS.** Out-of-fold log probability summed per block, from NUTS and from the quick
scorer's MAP fits of the same folds:

| block | trials | NUTS | quick MAP | NUTS - MAP | NUTS gain over plain RSA (official) |
|---|---:|---:|---:|---:|---:|
| E | 27949 | -13245 | -13245 | -0.1 | +621 |
| closed | 35971 | -26167 | -26166 | -0.7 | +1967 |
| pilot1_exp1 | 2952 | -12424 | -12427 | +2.7 | +88 |
| pilot1_exp2 | 4530 | -12304 | -12305 | +1.0 | +212 |
| s1_open_exp1 | 4750 | -13329 | -13328 | -0.9 | +82 |
| s1_open_exp2 | 3925 | -13192 | -13192 | -0.3 | +44 |
| s1_open_exp3 | 6840 | -5439 | -5440 | +1.1 | +390 |
| s1_fixed | 13598 | -11722 | -11723 | +0.5 | +1057 |
| **all** | 100515 | -107822 | -107825 | +3.2 | **+4461** |

**The two agree to 3 points in 107,822.** So the quick scorer's comparisons in sections 3 to 5 can be read as NUTS
comparisons to within a few points. (The last column differs from section 3's table by up to 35 in a block, 9 in
all. That table's plain RSA is the quick scorer's refit on the 22 local columns; this one's is the official fit
(NUTS, on all 24 columns), which scores 34 higher on the literature, 29 higher on production and 26 to 30 lower on
the closed campaign and the fixed chain.)

**Leave one block out** (`scripts/rsa/challenge/transfer.py`). For each block in turn, the theory's parameters are
fitted to the other seven blocks, held there, and only the left-out block's link parameters are fitted (on four of
its five folds; the fifth is scored). Nothing of a block reaches the theory's parameters that predict it.

| theory | gain over plain RSA | the entry's lead | in SEs |
|---|---:|---:|---:|
| **the entry** | **+4,080** | | |
| control: closed c1e2 with its own speaker | +3,684 | +397 | 4.5 |
| closed c1e2 | +3,494 | +586 | 4.1 |
| fixed2 | +3,148 | +932 | 3.8 |
| fixed3 | +2,890 | +1,191 | 3.0 |
| best grid theory | +2,172 | +1,909 | 9.5 |
| open3 | +1,926 | +2,154 | 7.9 |
| consolidation superset | +1,921 | +2,159 | 8.3 |

- The entry keeps its score on every block but one: literature +673 (+656 when the block is in the fit), closed
  +1,906 (+1,938), fixed chain +1,069 (+1,030). Its parameters move little when one of those blocks is left out:
  `alpha` 4.8 to 5.6, `noise` 0.40 to 0.44, `blur` 0.17 to 0.24, `w_singleton` 0.89 to 0.96, `w_distinct` 0.61 to
  0.70, `w_richest` 0.69 to 0.93, `w_valence` 1.06 to 1.09.
- **The exception is production: +36 instead of +418.** With no production data in the fit, the speaker's
  parameters come from listeners alone (`alpha` 9.0, `blur` 0.75), and that speaker is too sharp for what people say
  (section 5). The closed theory's control behaves the same way (+47).
- The superset, with 15 parameters, falls below plain RSA on the literature when the literature is left out (-410).

## 7. What "no cheating" meant, and what a verifier should know

- **No display or study is named in the code.** The file reads the display's word-by-object matrix, the feature
  counts, the framing, whether a word was heard, and which word. There is no table, no case list and no number other
  than 1 and 0 used as identities.
- **Same gates, same priors.** The entry passes the gates the open arm's theories pass, with priors of the usual
  kind (LogNormal(0, 1), Beta(1, 5), Normal(0, 1)).
- **Not golfed.** The complexity measure is taken on the file as written for reading: named intermediate values,
  one `scene` function shared by listener and speaker, a docstring that says what it does.
- **One submission.** The file was frozen at commit `b64e6397`, before its NUTS cross-validation, and has not changed
  (sha256 `49d205f0...8d61cf6`). The search continued after that only to test whether anything should replace it
  (v110 to v113); nothing did.
- **Everything tried is logged**: 65 variant files in `data/rsa_open/challenge/variants/`, with scores in
  `data/rsa_open/challenge/VARIANTS.md` and `variant_scores.json`.
- **It uses `is_prior` twice.** Like every theory in this format, the listener returns its prior when no word was
  said. The entry also switches the richest-object pull on for those trials only. That is a property of the trial
  a listener can see, and the fixed chain's theories do the same, but it is the entry's one piece of case
  structure.
- **The data were all in view.** See section 1. The local corpus was rebuilt from committed files and checked against
  the official index block by block (`scripts/rsa/challenge/build_corpus.py`); the unlicensed studies were never
  fetched; open pilot 1's experiment 3 was never read.
- **Scores for the other theories are the official ones** wherever a table says so, and local refits with the same
  quick scorer where it says that.

## 8. Files

| what | where |
|---|---|
| the entry, with its manifest | `data/rsa_open/challenge/submission/` |
| the control (closed c1e2 with its own speaker), with its manifest | `data/rsa_open/challenge/control/` |
| every variant tried | `data/rsa_open/challenge/variants/`, `VARIANTS.md`, `variant_scores.json` |
| the local NUTS cross-validation and the transfer check | `data/rsa_open/challenge/checks/` |
| the local corpus builder and its check against the official index | `scripts/rsa/challenge/build_corpus.py` |
| the quick scorer; the official procedure run locally | `scripts/rsa/challenge/fastcv.py`, `nuts_cv.py` |
| gates and complexity for a file | `scripts/rsa/challenge/check_submission.py` |
| tables in this document | `scoreboard.py`, `nuts_report.py`, `compare_local.py`, `transfer.py`, `transfer_table.py`, `variant_log.py` |
| scoring on Sherlock, and the held-out test | `docs/auto_open/HANDOFF_challenge_scoring.md` |
