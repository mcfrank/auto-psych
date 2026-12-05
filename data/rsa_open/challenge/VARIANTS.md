# Challenge: every variant tried

Written by `scripts/rsa/challenge/variant_log.py` (the cloud session; not reviewed by a person). Gain: summed out-of-fold log probability over plain RSA, by the quick MAP cross-validation (`fastcv.py`) on the 22 study columns this repository may hold; SE: clustered by unit. Halstead volume and parameters are on active code (`src/rsa_open/complexity.py`). The official score is the Sherlock fit; these are estimates.

| file | what it is | parameters | Halstead | gain | SE |
|---|---|---:|---:|---:|---:|
| `v01_c1e2_own_speaker` | v01: closed chain 1's contrastive extremity noisy speaker, unchanged, except that its speaker is exposed: production data are scored on the speaker the listener reasons about, not on the listener reversed. | 9 | 5232 | +4145 | 232 |
| `v02_no_extremity` | v02: v01 without the extremity term of the prior. | 8 | 4854 | +4138 | 232 |
| `v03_no_distinct` | v03: v01 without the distinctiveness term of the prior. | 8 | 4982 | +3611 | 229 |
| `v04_no_noise` | v04: v01 without the speaker's transmission noise. | 8 | 4764 | +3925 | 228 |
| `v05_no_similarity` | v05: v01 with standard informativity (every competitor counts fully; no similarity weighting). | 8 | 5117 | +4059 | 233 |
| `v06_no_features` | v06: v01 without the feature-count term of the prior. | 8 | 5086 | +3759 | 229 |
| `v07_no_singleton` | v07: v01 without the singleton term of the prior. | 8 | 4911 | +3510 | 221 |
| `v10_exception` | v10: v02 plus an exception use of words. A speaker may use a word for an object that lacks it ("the one without it"), as informative as that reading is (how few objects lack the word), at relative weight rho; the listener weighs both readings of what it hears. | 9 | 5056 | +4058 | 262 |
| `v20_sole_exception` | v20: v02 plus an exception reading in the listener: with probability rho it takes the word to point at the one object the word is false of, when there is exactly one. | 9 | 5309 | +4165 | 232 |
| `v21_odd_value` | v21: v02 plus an odd-one-out reading in the listener: with probability rho it takes the word to point at an object whose value on that feature no other object shares. | 9 | 5604 | +4168 | 232 |
| `v22_valence` | v22: v20 plus valence: a favourite (or least favourite) framing shifts the prior toward objects with more (or fewer) features. | 10 | 5479 | +4259 | 235 |
| `v23_dup_log` | v23: v20 with a graded duplicate penalty (minus the log of an object's identical copies) in place of the singleton indicator. | 9 | 5276 | +4149 | 230 |
| `v30_valence` | v30: v02 plus valence: a favourite (or least favourite) framing shifts the prior toward objects with more (or fewer) features. | 9 | 5022 | +4232 | 235 |
| `v31_ushape` | v31: v30 plus a U-shaped term in the prior: an object in the middle of the display's range of feature counts is less salient than one at either end. | 10 | 5497 | +4233 | 236 |
| `v32_ushape_no_distinct` | v32: v31 without the distinctiveness term. | 9 | 5235 | +3644 | 234 |
| `v33_minmax` | v33: v30 plus two indicators in the prior: having the fewest, and the most, features in the display. | 11 | 5483 | +4232 | 236 |
| `v34_minmax_no_distinct` | v34: v33 without the distinctiveness term. | 10 | 5222 | +3702 | 233 |
| `v40_compact` | v40: v30 rewritten compactly, with three simplifications: every competitor a word is true of counts fully (no similarity weighting), objects are compared on their words alone, and noise is the relative weight of saying another true word than the one intended. | 8 | 3936 | +4150 | 235 |
| `v41_similarity` | v41: v40 with competitors weighted by their similarity to the target (a word is less useful the more objects like the target it is also true of). | 9 | 4022 | +4234 | 235 |
| `v42_load` | v42: v40 with a speaker less precise about objects with more words (rationality alpha / (1 + w_load * (words - 1))). | 9 | 4172 | +2603 | 271 |
| `v43_noise_mass` | v43: v40 with noise as a fixed chance of saying a random true word, whatever the number of true words. | 8 | 4260 | +4207 | 236 |
| `v44_no_noise` | v44: v40 without speaker noise. | 7 | 3412 | +3843 | 229 |
| `v45_sim_noise_mass` | v45: v41 with noise as a fixed chance of saying a random true word (v43's form). | 9 | 4346 | +4287 | 234 |
| `v46_crowding` | v46: v41 with one crowding term in the prior in place of the singleton and distinctiveness terms: an object is less salient the more objects like it the display holds, by the same similarity that weights a word's competitors. | 8 | 3823 | +4036 | 235 |
| `v47_no_gray` | v47: v41 without the greyscale term. | 8 | 3872 | +4226 | 235 |
| `v48_no_familiar` | v48: v41 without the familiarization term. | 8 | 3863 | +4213 | 233 |
| `v50_lead` | v50: v45 without the greyscale term (8 nats), and with a word's competitor count floored at the target itself, so a word false of an object never divides by a near-zero count. | 8 | 4237 | +4280 | 234 |
| `v51_empty` | v51: v50 plus a prior term for an object with no words. | 9 | 4405 | +4279 | 234 |
| `v52_split_distinct` | v52: v50 with distinctiveness split in two: words an object has that others lack, and words it lacks that others have. | 9 | 4737 | +4313 | 233 |
| `v53_mean_distinct` | v53: v50 with distinctiveness as the mean, not the sum, of an object's distances to the others. | 8 | 4247 | +4294 | 235 |
| `v54_prior_discount` | v54: v53 with the prior raised to a power once a word is heard (below 1: salience counts for less against what the speaker said). | 9 | 4362 | +4292 | 236 |
| `v60_no_familiar` | v60: v53 without the familiarization term. | 7 | 4086 | +4276 | 233 |
| `v61_no_valence` | v61: v53 without valence. | 7 | 4083 | +4206 | 231 |
| `v62_no_singleton` | v62: v53 without the singleton term. | 7 | 4019 | +3688 | 226 |
| `v63_no_distinct` | v63: v53 without the distinctiveness term. | 7 | 4050 | +3470 | 229 |
| `v64_no_features` | v64: v53 without the plain feature-count term (valence still acts on the count). | 7 | 4118 | +3740 | 233 |
| `v65_no_blur` | v65: v53 without similarity weighting of a word's competitors. | 7 | 4118 | +4211 | 237 |
| `v66_core` | v66: v53 without familiarization and without valence (seven parameters). | 6 | 3924 | +4187 | 228 |
| `v70_l2_plain` | v70: v60 with a second level: the speaker's fit of a word to an object is then how strongly the first listener picks the object on hearing it. | 7 | 4241 | +4230 | 238 |
| `v71_l2_alpha` | v71: v70 with the second speaker as sharp as the first (the same alpha). | 7 | 4346 | +4152 | 239 |
| `v72_l2_beta` | v72: v70 with the second speaker's own sharpness. | 8 | 4428 | +4230 | 238 |
| `v80_unique` | v80: v60 plus a uniqueness presupposition: once a word is heard, an object with an identical twin (which no word can single out) is discounted further. | 8 | 4300 | +4307 | 233 |
| `v81_unique_only` | v81: v80 with the singleton effect only once a word is heard (none on prior trials). | 7 | 4171 | +4216 | 229 |
| `v83_unique_count` | v83: v80 with the discount graded by the number of identical objects. | 8 | 4343 | +4322 | 233 |
| `v84_rich_prior_only` | v84: v60 with feature richness drawing choices only when no word is heard. | 7 | 4164 | +4367 | 239 |
| `v85_rich_two` | v85: v60 with feature richness weighted separately when a word is heard. | 8 | 4306 | +4367 | 238 |
| `v86_all_two` | v86: v60 with every salience weight separate once a word is heard (how far prior and word trials disagree). | 10 | 4667 | +4381 | 238 |
| `v87_rich_unique` | v87: v84 plus the uniqueness presupposition graded by the number of identical objects. | 8 | 4386 | +4394 | 239 |
| `v88_valence_prior_only` | v88: v84 with the framing effect on richness also only when no word is heard. | 7 | 4180 | +4336 | 239 |
| `v89_rich_no_valence` | v89: v84 without the framing effect. | 6 | 3988 | +4271 | 235 |
| `v90_richest` | v90: v84 with the prior-trial pull toward the richest object (an indicator) instead of a weight per feature. | 7 | 4263 | +4452 | 241 |
| `v91_richest_barest` | v91: v90 plus a prior-trial pull toward the barest object. | 8 | 4504 | +4453 | 241 |
| `v92_richest_linear` | v92: v90 keeping the weight per feature as well. | 8 | 4405 | +4452 | 241 |
| `v93_valence_richest` | v93: v90 with the framing effect acting on the richest object too (both trial kinds). | 7 | 4249 | +4418 | 238 |
| `v95_richest_unique` | v95: v90 plus the uniqueness presupposition graded by the number of identical objects. | 8 | 4485 | +4472 | 241 |
| `v96_richest_no_blur` | v96: v90 without similarity weighting of a word's competitors. | 6 | 4134 | +4362 | 242 |
| `v100_no_valence` | v100: v90 without the framing effect. | 6 | 4085 | +4360 | 238 |
| `v101_no_singleton` | v101: v90 without the singleton term. | 6 | 4035 | +3743 | 230 |
| `v102_no_distinct` | v102: v90 without the distinctiveness term. | 6 | 4066 | +3871 | 237 |
| `v103_no_richest` | v103: v90 without the pull toward the richest object. | 6 | 4023 | +3709 | 231 |
| `v104_no_noise` | v104: v90 without the noisy speaker. | 7 | 4236 | +4212 | 237 |
| `v110_fixed2_own_speaker` | v110: the fixed chain's experiment-2 theory (contrastive anchor decision, depth 2), unchanged, except that its speaker is exposed: production data are scored on the speaker its depth-2 listener reasons about, not on the listener reversed. A control, like v01 for the closed theory: how would it score with the entry's advantage on production? | 2 | 12582 | +3758 | 251 |
| `v111_spoken_alpha` | v111: the entry with the speaker people are (production data) allowed its own rationality, apart from the speaker the listener assumes. | 8 | 4319 | +4454 | 241 |
| `v112_spoken_alpha_blur` | v112: v111 with the spoken speaker's own similarity blur as well. | 9 | 4451 | +4530 | 239 |
| `v113_spoken_noise` | v113: the entry with the spoken speaker's own noise, apart from the noise the listener assumes. | 8 | 4270 | +4461 | 241 |
| `challenge_similar_crowd_noisy_speaker` | Similar-crowd noisy speaker with a salience prior (the cloud session's challenge entry, 2026-12-05). | 7 | 4188 | +4452 | 241 |
| `closed_c1e2_contrastive_extremity_noisy_speaker` | closed campaign's best (c1e2) | 9 | 4727 | +3736 | 218 |
| `closed_c2e3_competition_endpoint_binding_lapse_l` | closed chain 2, experiment 3 | 13 | 10181 | +3376 | 206 |
| `cons_d2_dup_rich_emp_sur_red_asp_int_avo_comp_co` | consolidation superset |  | 13036 | +3751 | 231 |
| `cons_dup_sur_red_asp_int_comp_bind` | consolidation, after elimination |  | 9680 | +3526 | 216 |
| `fixed1_prototype_tier_confusion_l2` | fixed chain, experiment 1 | 2 | 7441 | +3305 | 229 |
| `fixed2_contrastive_anchor_decision_l2` | fixed chain, experiment 2 | 2 | 11257 | +3610 | 249 |
| `fixed3_sole_exclusion_shadowing_heuristic` | fixed chain, experiment 3 | 1 | 13021 | +2952 | 438 |
| `grid_d1_lstsingleton_bool_nocost` | best grid theory |  |  | +2229 | 185 |
| `open3_complexity_gated_retrieval_decision_l2` | open chain, experiment 3 | 2 | 8171 | +1881 | 309 |
