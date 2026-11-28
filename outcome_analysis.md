# Task 2 outcome analysis

Running log of what we observed, in order. Every number here was measured by our own code. Update it after each experiment: what we ran, what happened, and what we think it means. Keep unexplained numbers out.

Protocols: **warm** = leave-one-out by time, validation split, all 16,021 users. **cold** = true cold item vs 99 fixed negatives, 20,000 queries. Seed 258 unless noted.

---

## SUMMARY: everything tried, and what won

Test-set numbers, 3-seed means where a model trains. **warm** = all 16,021 users. **cold** = all 20,000 queries. **cold-B** = the 10,000-query half B used once the blend weight needed choosing (slightly higher than `cold` on the same model, so compare within a column, not across). Details and caveats for every row are in the dated entries below.

### Models

| Model | warm HR@10 | warm NDCG@10 | warm pairwise | cold HR@10 | cold pairwise | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `popularity` (floor) | 0.0239 | 0.0115 | 0.7365 | 0.1027 | 0.500 | the bar nothing trained could clear |
| `item_knn` | 0.0073 | 0.0041 | 0.6713 | chance | 0.500 | too sparse for neighbour counts; dropped |
| `content_only` (TF-IDF cosine, no learning) | 0.0033 | 0.0015 | 0.6394 | **0.2401** | 0.6446 | best cold of the simple models, worst warm |
| **`bpr` (required baseline)** | 0.0221 | 0.0106 | 0.6881 | 0.0986 | 0.5003 | at chance on cold by construction |
| **`bpr_content` (actual model)** | 0.0222 | 0.0106 | 0.7100 | **0.1833** | 0.5935 | **cold roughly doubles vs bpr**; warm a tie |
| `hybrid_bpr_content` (bpr + content, alpha 1) | 0.0223 | 0.0109 | 0.7274 | 0.1982 (cold-B) | 0.6074 | better than bpr, worse than the pop blend |
| `hybrid_pop_content` (raw count, alpha 2) | 0.0263 | 0.0125 | 0.7390 | 0.2397 (cold-B) | 0.6445 | first model to beat popularity on warm |
| `hybrid_logpop_content` (alpha 0.25) | 0.0262 | 0.0129 | 0.7595 | 0.2397 (cold-B) | - | log popularity tames the heavy tail |
| **`hybrid_final` (alpha 0.1, final content vector)** | **0.0266** | - | - | **0.2629 (cold-B)** | - | **best measured model on both protocols** |
| `hybrid_final` **as shipped** (alpha 2.0) | 0.0081 | 0.0041 | 0.7303 | 0.2629 (cold-B) | 0.6682 | personalised; gives up most of the warm score |

### Ablations of the content term (cold, same hyperparameters as `bpr_content`)

| Variant | cold HR@10 | cold NDCG@10 | reading |
| --- | --- | --- | --- |
| ingredients only | 0.1489 | 0.0732 | weaker than tags alone |
| tags only | 0.1752 | 0.0821 | tags carry more cold-start signal |
| both (`bpr_content`) | 0.1833 | 0.0913 | complementary |
| sum / sqrt(n) pooling instead of mean | 0.1877 | 0.0934 | marginally better on cold, worse on warm; mean kept |

### Everything else that was tried

| Change | Effect | Adopted |
| --- | --- | --- |
| **Nearest liked recipes (top-10) instead of one averaged profile** | cold-B HR@10 0.2402 -> **0.2627** (paired CI excludes 0); all of it from users with >20 likes, provably identical for users with <=10 | **yes** |
| log(1 + likes) instead of raw like count | warm NDCG@10 0.0125 -> 0.0129, pairwise 0.739 -> 0.760 | **yes** |
| Nutrition + log(minutes) block, weight 0.1 | cold-A NDCG@10 +0.0005 (rounding level); at weight 1.0 it costs 0.035 and pushes lists back to popular recipes | yes (negligible) |
| Word2Vec soft ingredient matching, weight 0.25 | cold neutral, pairwise +0.0017; at weight 1.0 costs 0.0070 NDCG@10, at 2.0 costs 0.0250 | yes, at 0.25 only |
| Word2Vec near-matches in the *explanations* | 23 of 60 recommendations gain a useful reason ("pasta sauce (like marinara sauce)") | **yes** |
| Weighting 5-star positives above 4-star | no consistent effect over 3 weights | no |
| Recency-weighting the user's likes | cold-A NDCG@10 0.1212 -> 0.1048 as decay 1.0 -> 0.8 | no |
| Capping the profile to N most recent likes | cold-A 0.1212 -> 0.0965 as cap None -> 5 | no |
| Per-user blend weight by history length | cannot affect cold at all; slightly worse on warm | no |
| Ingredient/tag block re-weighting, all-vs-core ingredients, BM25/sqrt IDF, vocabulary pruning | current handling already optimal on every axis; **removing IDF costs 16% of cold NDCG@10** | no change |
| Relaxed "same dish" scoring by recipe name | lifts every model ~5-7% relative, **ranking unchanged**; only 23% of held-out recipes have any partner | no (diagnostic) |

### What the table says

1. **The content term is what makes cold start work.** `bpr` is at chance on new recipes (pairwise 0.500); adding ingredients and tags roughly doubles HR@10. This is the clean, seed-stable win and the headline result.
2. **Nothing trained beat popularity on warm until popularity was put *inside* the model.** `bpr` and `bpr_content` both sit just below it; the blend that adds a popularity prior to content similarity is the first thing to clear it (0.0266 vs 0.0239).
3. **The best cold-start signal was never learned.** An unlearned TF-IDF cosine (`content_only`) beats the learned content term on cold items. The value came from the features, not from the learning.
4. **Almost every "improvement" idea failed**, and the failures are consistent: anything that raised warm accuracy moved the model toward recommending globally popular recipes (BPR fills 96% of its slots with the 50 most-liked recipes), and anything that made recommendations personal lowered warm accuracy. The shipped model deliberately takes the personal end of that trade.
5. **The low warm numbers are not a metric artefact.** Relaxing the definition of a correct answer lifted every model by a few percent and changed no verdict.

---

---

## 1. Data (2026-11-23)

Rebuilt from raw with Shivam's pipeline. The splits match `docs/split_summary.md` exactly, and the leakage checks passed.

| Item | Value |
| --- | --- |
| Users | 16,021 |
| Items (all) | 37,851 (34,066 warm, 3,785 cold) |
| Train / val / test | 415,667 / 16,021 / 16,021 |
| Cold test queries | 20,000 (each with 99 negatives) |
| Density (warm) | 7.6e-4 |
| Train positives per user | median 7, mean 25.9, max 2,454 (long tail) |

Observations and quirks:
- Activity is very skewed, so light users have little history. This is where the content model should help most.
- 2 warm items (`item_idx` 37845, 37846) have no train interactions. Plain BPR cannot learn them.
- 15 Task 2 recipes have an empty `core_ingredient_ids`. The pooled-embedding code must handle empty bags.
- The ingredient normalization gave 11,910 forms here vs 11,912 in Shivam's notes. This does not affect the splits.

## 2. Evaluator sanity checks

| Check | Result | Meaning |
| --- | --- | --- |
| Popularity on cold items | HR@10 0.103, pairwise 0.500 | Chance level (expected 0.10 and 0.50), so the cold evaluator is correct |
| Toy-data tests | 5 of 5 pass | Masking, sampler and training behave correctly |
| Full test suite | 105 pass | |

## 3. First untuned numbers (warm val, cold)

| Model | Protocol | HR@10 | NDCG@10 | Pairwise acc |
| --- | --- | --- | --- | --- |
| Popularity | warm | 0.0249 | 0.0120 | 0.746 |
| Popularity | cold | 0.1027 | 0.0459 | 0.500 |
| BPR (k 32, lr 1e-3, 12 epochs, untuned) | warm | 0.0172 | 0.0083 | 0.745 |
| BPR (same) | cold | 0.0951 | 0.0430 | 0.496 |

What we think:
- BPR is **undertrained, not broken**. Loss fell steadily (0.689 to 0.490) and validation NDCG was still rising at epoch 12, so early stopping never triggered.
- BPR is on par with popularity on warm so far. We cannot conclude anything until it is tuned.
- Untrained BPR sits at chance on cold items, as designed. That is the gap the content model should close.
- Validation during training used a 1,000-user sample, which is noisy. Final numbers use all users.

## 4. Design decisions (agreed with Aditi)

| # | Decision | Choice |
| --- | --- | --- |
| 1 | Negative sampling | Try both uniform and popularity^0.75 |
| 2 | Content in the actual model | Ingredients plus tags together; ingredients-only and tags-only as ablations |
| 3 | Regularizing the content term | Strong, tuned separately |

Rules kept: same tuning budget for both models, tune on validation only, touch test once, 3 seeds, log every number with `log_result`.

## 5. Open questions
- Will tuned BPR beat popularity on warm?
- Does the content model help on warm, or only on cold and light users? If it loses on warm, report it honestly and explain.

## 6. Experiment log
Add one entry per experiment below: date, what changed, result, interpretation.

### 2026-11-23: BPR, single run, early stopping on
Config: k 32, reg 1e-4, lr 1e-3, uniform negatives, batch 4096, seed 1, patience 5 (validation on a 1,000-user sample).

| Epoch | Train loss | Val NDCG@10 (sampled) |
| --- | --- | --- |
| 1 | 0.689 | 0.0000 |
| 9 | 0.563 | 0.0044 |
| 15 | 0.417 | **0.0078** (best) |
| 19 | 0.342 | 0.0069 |

Stopped after 20 epochs and kept the epoch-15 weights (14 s on MPS).

Full evaluation of the kept model: warm val NDCG@10 0.0090, HR@10 0.0186, pairwise 0.7516. Cold HR@10 0.0954, pairwise 0.4957 (chance).

Interpretation:
- **Overfitting:** train loss kept falling while validation peaked at epoch 15 and then fell. reg 1e-4 is probably too weak, so the search must include larger regularization.
- At this setting BPR (NDCG@10 0.0090) is still **below popularity** (0.0120) on warm. This is one untuned run, so no conclusion yet.
- Cold stays at chance, as expected for the baseline.
- Epochs are cheap (about 0.5 s), so a 12-config search per model is affordable.

### 2026-11-24: BPR hyperparameter search (12 random configs of the 54-point grid)
Grid: k {16, 32, 64} x reg {1e-5, 1e-4, 1e-3} x lr {5e-4, 1e-3, 2e-3} x negatives {uniform, pop^0.75}. The 12 configs were drawn with seed 258 and are reused unchanged for the content model. Seed 1 for training. Early stopping on a 4,000-user validation sample (patience 5). Ranking metric: NDCG@10 on all 16,021 validation users. Test set not touched. Raw rows: `results/task2_tuning_bpr.json`.

| k | reg | lr | neg | best epoch | val NDCG@10 | val HR@10 | val pairwise |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 1e-4 | 5e-4 | pop | 18 | **0.0105** | 0.0219 | 0.7024 |
| 16 | 1e-3 | 1e-3 | pop | 12 | 0.0104 | 0.0215 | 0.7108 |
| 16 | 1e-5 | 2e-3 | pop | 5 | 0.0103 | 0.0217 | 0.6993 |
| 16 | 1e-4 | 2e-3 | uniform | 17 | 0.0103 | 0.0208 | 0.7666 |
| 64 | 1e-5 | 5e-4 | uniform | 56 | 0.0099 | 0.0199 | 0.7537 |
| 32 | 1e-4 | 2e-3 | uniform | 10 | 0.0096 | 0.0200 | 0.7546 |
| 64 | 1e-5 | 2e-3 | uniform | 17 | 0.0094 | 0.0184 | 0.7479 |
| 32 | 1e-5 | 1e-3 | pop | 12 | 0.0094 | 0.0192 | 0.6956 |
| 64 | 1e-4 | 2e-3 | uniform | 17 | 0.0093 | 0.0183 | 0.7482 |
| 64 | 1e-4 | 5e-4 | pop | 26 | 0.0084 | 0.0176 | 0.6847 |
| 64 | 1e-3 | 2e-3 | pop | 5 | 0.0084 | 0.0175 | 0.6639 |
| 64 | 1e-4 | 2e-3 | pop | 5 | 0.0082 | 0.0172 | 0.6621 |

Selected by the rule (best val NDCG@10): **k 16, reg 1e-4, lr 5e-4, pop negatives**.

Observations:
- **No BPR config beats popularity** (validation NDCG@10 0.0120). The best is 0.0105.
- All four best configs use k=16; the worst ones use k=64. Larger maps overfit more (consistent with the earlier run, where validation peaked and then fell).
- Negative sampling trades off: pop negatives give slightly higher NDCG@10 and HR@10, but uniform negatives give much higher pairwise accuracy (0.75 to 0.77 vs 0.66 to 0.71). NDCG@10 is the selection metric, so pop wins by the rule.
- The top four configs differ by 0.0002 in NDCG@10. No confidence intervals were computed, so their order is not reliable.
- reg showed no clear effect in this sample.
- One run reports 5,224 s of run time against 14 to 82 s for the others. Probably the laptop slept during that run; not verified. Its scores look normal.

Hypothesis (not yet tested): with a median of 7 liked recipes per user, interactions alone carry little signal, so the content model should help. The content model will use the same 12 configs.

### 2026-11-24: first content-model runs (exploratory, single seed, untuned)
Implemented `BPRContent`: x_i = [mean of core-ingredient vectors, mean of tag vectors], score = (b_i + w.x_i) + gamma_u.(e_i + W x_i), cold items' free parts (e_i, b_i) zeroed at scoring. Unit tests: 110 pass, including "W = w = 0 gives the BPR scores" and a toy cold-start test. One toy test was first written too weakly (10 cold items made chance-level ranks too noisy; plain BPR averaged 3.5 vs chance 5.5 on one seed). Re-checked over 5 seeds: plain BPR 3.9 to 6.7 with 10 cold items, 4.7 to 5.5 with 60; the content model 1.0 in all. The test now uses 60 cold items.

Config for all rows: k 16, reg 1e-4, lr 5e-4, pop negatives, seed 1, 4,000-user sampled validation for early stopping. Only the content penalty (`reg_content`) varies. Warm numbers are on all validation users.

| Model | epochs (best) | warm NDCG@10 | warm HR@10 | warm pairwise | cold NDCG@10 | cold HR@10 | cold pairwise |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bpr | 23 (18) | 0.0105 | 0.0219 | 0.702 | 0.0425 | 0.0957 | 0.500 |
| bpr_content, reg_content 0.1 | 23 (18) | 0.0105 | 0.0219 | 0.702 | 0.0449 | 0.1016 | 0.506 |
| bpr_content, reg_content 0.01 | 17 (12) | 0.0108 | 0.0227 | 0.713 | 0.0882 | 0.1777 | 0.583 |
| bpr_content, reg_content 0.001 | 14 (9) | 0.0094 | 0.0189 | 0.701 | 0.1009 | 0.2072 | 0.625 |

Warm NDCG@10 by user bucket (light / medium / heavy): bpr 0.0131 / 0.0108 / 0.0070; content 0.01: 0.0135 / 0.0113 / 0.0072; content 0.001: 0.0120 / 0.0093 / 0.0064.

Observations:
- bpr reproduces the search result (0.0105).
- reg_content 0.1 makes the warm numbers identical to bpr (content path suppressed), consistent with the nested property.
- Content roughly doubles cold NDCG@10 and HR@10 at reg_content 0.01 and more at 0.001. Plain BPR on cold items is at chance (pairwise 0.500).
- Trade-off: weaker content penalty gives better cold but worse warm.
- Warm gain at 0.01 (0.0108 vs 0.0105) is tiny; no CI and one seed, so not established. All BPR variants are still below popularity (0.0120).
- Light users have the highest NDCG@10 in every row, heavy the lowest. Unexpected; not investigated.

**Process note (honest):** the cold query set is the only cold evaluation (no cold validation split). I printed cold numbers for three reg_content values, which is peeking at the evaluation set. Treat these three cold readings as exploratory. Selection of reg_content must use warm validation NDCG@10 only; cold is reported once for the selected config. By that rule 0.01 is currently the best of the three.

Open decision: select on warm validation only (clean), or ask Shivam for a cold validation split (splits are Shivam's; would need his approval).

### 2026-11-24: design discussion on mean pooling and what the content features cannot see
Raised by Aditi while reviewing the content model. Recorded here so the limits are stated honestly in the write-up.

**Why mean pooling (and not sum).** The mean is the sum divided by the number of ingredients, so it has the same direction and differs only in scale. With a raw sum, a recipe with many mild ingredients gets a bigger vector than a short recipe with strong ones, so the score would partly measure ingredient count. Mean is a common default for bag-of-features models (fastText, YouTube-style watch-history averaging); some libraries (LightFM) sum instead, so sum is also legitimate. We use mean for the main model. Planned ablations to test whether the mean throws away useful signal: sum / sqrt(n), and unit direction times a learned size. Not run yet.

**Limit 1: recipes with the same ingredient set are indistinguishable by content.** The model sees only which ingredients are listed, not how much of each. A recipe with a lot of X and a little Y and one with a lot of Y and a little X both list {X, Y}, so they get exactly the same pooled vector and the same content term. The data has no quantities (docs/data_notes.md, section 8), so no pooling choice (mean or sum) can separate them. What can separate them: the learned free vector e_i (only for recipes with training orders) and the tags. Two brand-new recipes with the same ingredients and tags would get the same score.

**Limit 2: "strength" lives in the ingredient vector, not in the recipe.** An ingredient whose learned vector is large pulls every recipe containing it; the model has no notion of how much of it a given recipe uses.

**Limit 3 (correction of an earlier claim):** I said that two recipes whose averaged vectors are close "usually have a similar taste profile". That is an untested hypothesis, not a result. With k-dimensional vectors, two different ingredient sets rarely average to exactly the same point, but nearness in the learned space is only meaningful if the model learned a useful space; it should be checked, for example through the nearest-neighbour examples in the notebook.

**Not verified / open:** whether the order of the ingredient list carries information about amounts (main ingredients listed first). Not checked and not used; it would need testing before we rely on it.

**For the notebook's honest-limits section:** no recipe quantities; content features cannot separate recipes with the same ingredient set and tags; mean pooling discards ingredient count.

### 2026-11-24: rating-weighted loss (5-star positives weighted above 4-star)
Added `rating_weight` to `TrainConfig`: each training pair's loss is weighted 1 for a 4-star positive and `rating_weight` for a 5-star one (normalized by the batch weight sum; 1.0 reproduces the old loss exactly, covered by a test). Data context: 83% of train positives are 5-star, 17% are 4-star; only 17,180 explicit 1 to 3 star ratings exist (about 4% of the positive count), and 66% of users have none, so low ratings are too sparse to use as the main negative signal (not tried). 7,665 reviews have rating 0 (no stars).

Setup: k 16, reg 1e-4, lr 5e-4, pop negatives, reg_content 0.01 for the content model, seed 1. Warm validation only (cold deliberately not printed, see the process note above).

| Model | 5-star weight | epochs (best) | val NDCG@10 | val HR@10 | val pairwise | NDCG@10 light / medium / heavy |
| --- | --- | --- | --- | --- | --- | --- |
| bpr | 1 | 23 (18) | 0.0105 | 0.0219 | 0.702 | 0.0131 / 0.0108 / 0.0070 |
| bpr | 2 | 21 (16) | 0.0106 | 0.0221 | 0.698 | 0.0129 / 0.0112 / 0.0071 |
| bpr_content | 1 | 17 (12) | 0.0108 | 0.0227 | 0.713 | 0.0135 / 0.0113 / 0.0072 |
| bpr_content | 2 | 12 (7) | 0.0099 | 0.0203 | 0.695 | 0.0121 / 0.0107 / 0.0066 |
| bpr_content | 3 | 30 (25) | 0.0107 | 0.0220 | 0.739 | 0.0129 / 0.0115 / 0.0074 |

Observations:
- No consistent effect. BPR moves 0.0105 to 0.0106; the content model goes down at weight 2 and back up at weight 3, which looks like noise rather than a trend. One seed, no confidence intervals, so this is not proven either way.
- Pairwise accuracy is 0.739 at weight 3 while NDCG@10 is flat; not investigated.
- The weight-1 rows reproduce the earlier runs exactly.

Decision: leave `rating_weight` at 1.0 (not adopted). Possible later check with 3 seeds only if there is time.

Test process note: a first version of the new unit test failed because each model was built before the seed was set, so the two runs started from different random dots (a flaw in the test, not in the weighting); fixed by seeding before building each model.

### 2026-11-24: content search and FINAL test results (3 seeds)
**Content search** (`python -m task2_recsys.run_experiments search-content`, raw rows in `results/task2_tuning_bpr_content.json`): the same 12 base configs as the BPR search, each with one content penalty drawn from {0.001, 0.01, 0.1} (12 trials per model, equal budget; the content model's penalty is its extra knob). Selection rule: best NDCG@10 on all validation users only. Winner: **k 16, reg 1e-4, lr 5e-4, pop negatives, reg_content 0.01**, val NDCG@10 0.0108 (BPR winner: same base config, 0.0105). Top configs: 0.0108, 0.0106, 0.0104, 0.0101; bottom 0.0061 (k 64, reg_content 0.001). Where reg_content was 0.1 the content model equals BPR to 4 decimals (content path suppressed). The best content-vs-BPR validation gap on a matched base config is +0.0007 (k 32), the worst -0.0023 (k 64, weak penalty).

**Final runs** (`python -m task2_recsys.run_experiments final`): seeds 1, 2, 3 per winner, early stopping on a 4,000-user validation sample, then the TEST split for the first time. Models saved in `models/task2/{bpr,bpr_content}_seed{1,2,3}.pt`; 245 rows logged to `results/results.jsonl`. Table = mean over seeds; CI = average of the seeds' 95% bootstrap intervals over users (user-sampling only, not a CI of the seed mean).

Warm test (16,021 users, leave-one-out by time):

| Model | HR@10 | NDCG@10 | Pairwise acc |
| --- | --- | --- | --- |
| popularity | 0.0239 [0.0215, 0.0262] | 0.0115 [0.0102, 0.0128] | 0.7365 [0.7312, 0.7415] |
| bpr | 0.0221 [0.0198, 0.0243] | 0.0106 [0.0094, 0.0118] | 0.6881 [0.6831, 0.6929] |
| bpr_content | 0.0222 [0.0200, 0.0245] | 0.0106 [0.0094, 0.0119] | 0.7100 [0.7052, 0.7148] |

Cold test (20,000 queries, true cold item vs 99 fixed negatives):

| Model | HR@10 | NDCG@10 | Pairwise acc |
| --- | --- | --- | --- |
| popularity | 0.1027 [0.0985, 0.1066] | 0.0459 [0.0438, 0.0478] | 0.5000 |
| bpr | 0.0986 [0.0945, 0.1027] | 0.0444 [0.0423, 0.0464] | 0.5003 [0.4963, 0.5042] |
| bpr_content | 0.1833 [0.1779, 0.1882] | 0.0913 [0.0884, 0.0940] | 0.5935 [0.5894, 0.5972] |

Per-seed NDCG@10: warm bpr 0.0106 / 0.0108 / 0.0103, bpr_content 0.0107 / 0.0107 / 0.0104; cold bpr 0.0425 / 0.0449 / 0.0457, bpr_content 0.0882 / 0.0884 / 0.0972.

Warm NDCG@10 by user bucket (light / medium / heavy): popularity 0.0128 / 0.0120 / 0.0093; bpr 0.0122 / 0.0105 / 0.0086; bpr_content 0.0124 / 0.0103 / 0.0087.

What the numbers support:
- **Cold start: a clear, seed-stable win for content.** HR@10 0.183 vs 0.099, NDCG@10 0.091 vs 0.044, pairwise 0.594 vs 0.500; intervals are far apart and every content seed beats every BPR seed. Plain BPR and popularity are at chance (HR@10 about 0.10, pairwise 0.50), as designed.
- **Warm: content equals BPR on ranking** (NDCG@10 0.0106 both, HR@10 0.0222 vs 0.0221, intervals overlap almost completely). It is higher on pairwise accuracy (0.710 vs 0.688, intervals do not overlap), so it ranks better against random unseen items but not at the top of the list.
- **Popularity is not beaten on warm.** Its NDCG@10 (0.0115) and pairwise accuracy (0.7365) are at least as high as both trained models; for NDCG@10 and HR@10 the intervals overlap with BPR's, so this is "not beaten", not "clearly better". The honest message for the write-up: on this sparse warm task (median 7 liked recipes per user) a popularity floor is strong.
- **No effect by user bucket**: the three models are within noise in each bucket; the content model does not help light users on warm items (hypothesis from the plan not supported here).

Caveats / not done:
- A paired bootstrap of content vs BPR (same users) is not computed yet; the overlap statements above are read from separate intervals.
- The earlier exploratory cold readings (three penalties) preceded these final numbers; the config was chosen on warm validation only, and these test numbers are the single final reading of that config.
- Cold queries are a 20,000-query sample with 99 sampled negatives (not a full ranking).
- Ablations (ingredients-only, tags-only, content-only), the sum / sqrt(n) pooling variant, plots, the API (`recommend_similar`) and the rating-prediction task are still to do.
- Run times: two earlier search runs reported implausible wall times (5,224 s) because the laptop slept mid-run; the final runs used `caffeinate`.

### 2026-11-24: paired bootstrap on the final test results (CORRECTS an earlier statement)
Method: per-user (or per-query) values averaged over the 3 seeds, then `paired_bootstrap_ci` (1,000 resamples of the same users for both models), difference = first minus second. Script: scratchpad `paired.py`, which reloads the saved seed models; not yet a file in the repo.

| Protocol | Metric | Comparison | Difference [95% CI] | CI vs 0 |
| --- | --- | --- | --- | --- |
| warm test | NDCG@10 | content - bpr | +0.0001 [-0.0004, +0.0005] | includes 0 |
| warm test | HR@10 | content - bpr | +0.0001 [-0.0006, +0.0009] | includes 0 |
| warm test | pairwise | content - bpr | +0.0219 [+0.0201, +0.0237] | excludes 0 |
| warm test | NDCG@10 | popularity - content | +0.0008 [+0.0003, +0.0014] | excludes 0 |
| warm test | HR@10 | popularity - content | +0.0017 [+0.0004, +0.0029] | excludes 0 |
| warm test | pairwise | popularity - content | +0.0265 [+0.0230, +0.0304] | excludes 0 |
| cold test | NDCG@10 | content - bpr | +0.0469 [+0.0439, +0.0499] | excludes 0 |
| cold test | HR@10 | content - bpr | +0.0847 [+0.0794, +0.0902] | excludes 0 |
| cold test | pairwise | content - bpr | +0.0931 [+0.0888, +0.0976] | excludes 0 |
| cold test | HR@10 | popularity - content | -0.0806 [-0.0870, -0.0742] | excludes 0 |

Conclusions:
- Cold start: content is clearly better than both BPR and popularity.
- Warm top-of-list ranking (HR@10, NDCG@10): content and BPR are statistically tied; both are slightly but significantly below popularity.
- Warm pairwise accuracy: content is better than BPR but still below popularity.
- **Correction:** the entry above said popularity was "not beaten" on warm because the separate intervals overlapped. The paired test shows popularity is significantly better than the content model on warm HR@10 and NDCG@10 (small margin, about 0.0008 NDCG@10). Overlap of separate intervals is not a valid test of a difference between two models on the same users. Use this paired table in the write-up.
- Caveat: the intervals resample users (queries) only; the seed-to-seed variation is shown by the per-seed values above.

**Summary of the message for the write-up:** reading the menu (ingredients and tags) roughly doubles the cold-start hit rate and does not change warm ranking versus plain BPR; on this sparse warm task simple popularity remains a slightly stronger ranker than both.

### 2026-11-24: ablations (test set, 3 seeds, same hyperparameters as the content winner, NOT re-tuned)
Run: `python -m task2_recsys.run_experiments ablations`; the paired comparison is now in the repo as `python -m task2_recsys.run_experiments paired` and reproduces the earlier paired table exactly. Variants: `bpr_content_ing_only` (tags zeroed), `bpr_content_tags_only` (ingredients zeroed), `bpr_content_sqrtn` (sum / sqrt(n) pooling instead of mean; **not a standard model name** in `shared/results.py`, so a warning is printed; tell Aditya before the notebook uses it), and `content_only` (no training: a user's profile is the mean TF-IDF vector of the core ingredients and tags of their train positives, scored by cosine similarity; deterministic, so logged without a seed). Intervals as before (user bootstrap, averaged over seeds).

Warm test:

| Model | HR@10 | NDCG@10 | Pairwise |
| --- | --- | --- | --- |
| popularity | 0.0239 | 0.0115 | 0.7365 |
| bpr | 0.0221 | 0.0106 | 0.6881 |
| content_only | 0.0033 [0.0024, 0.0042] | 0.0015 [0.0011, 0.0019] | 0.6394 |
| bpr_content_tags_only | 0.0219 | 0.0104 | 0.6843 |
| bpr_content_ing_only | 0.0215 | 0.0103 | 0.7003 |
| bpr_content_sqrtn | 0.0209 | 0.0101 | 0.6999 |
| bpr_content (full) | 0.0222 | 0.0106 | 0.7100 |

Cold test:

| Model | HR@10 | NDCG@10 | Pairwise |
| --- | --- | --- | --- |
| popularity | 0.1027 | 0.0459 | 0.5000 |
| bpr | 0.0986 | 0.0444 | 0.5003 |
| **content_only** | **0.2401 [0.2341, 0.2459]** | **0.1216 [0.1182, 0.1248]** | **0.6446** |
| bpr_content_tags_only | 0.1752 | 0.0821 | 0.5735 |
| bpr_content_ing_only | 0.1489 | 0.0732 | 0.5645 |
| bpr_content_sqrtn | 0.1877 | 0.0934 | 0.5966 |
| bpr_content (full) | 0.1833 | 0.0913 | 0.5935 |

Per-seed cold NDCG@10: full 0.0882 / 0.0884 / 0.0972; ing_only 0.0723 / 0.0751 / 0.0723; tags_only 0.0809 / 0.0833 / 0.0821; sqrtn 0.0890 / 0.0906 / 0.1005.

What the numbers support:
- **The simplest content model beats our learned model on cold start.** `content_only` (TF-IDF cosine, no training) has cold HR@10 0.240 vs 0.183 for `bpr_content` and 0.099 for BPR, with non-overlapping intervals. It is very poor on warm (NDCG@10 0.0015, about a seventh of BPR). So the learned content model is much better than BPR on cold but is NOT the best cold-start method here. This must be stated in the write-up.
- Both feature families help on cold, and they are complementary: tags-only 0.175 HR@10, ingredients-only 0.149, both together 0.183. Tags carry more cold-start signal than ingredients alone.
- On warm, every learned variant is within noise of BPR for HR@10 and NDCG@10. Pairwise: ingredients help (0.700 vs 0.688), tags alone do not (0.684), both together best (0.710).
- sum / sqrt(n) vs mean: on cold it is slightly higher in all three seeds (HR@10 0.1877 vs 0.1833; NDCG@10 0.0934 vs 0.0913), on warm slightly lower (0.0101 vs 0.0106). The gaps are small, no paired test was run, so this is only weak support for keeping a little of the ingredient-count information.

Hypotheses (NOT tested):
- Why content_only wins cold: our model's content term is regularized and trained only on warm interactions, and the penalty was chosen on warm validation, which trades cold performance for warm. This is consistent with the earlier exploratory runs, where a weaker content penalty (0.001) moved cold HR@10 from 0.178 to 0.207 while lowering warm NDCG@10. TF-IDF weighting of rare ingredients and tags might also help; not tested.
- Selecting the penalty on warm validation (the clean rule we chose) may be the reason the learned model sits below content_only on cold.

Caveats: the ablations reuse the full model's hyperparameters, so a variant could improve with its own tuning; one hyperparameter setting each; intervals resample users only.

Open options (not done): a hybrid that blends the content_only cosine with the BPR score (cheap, no extra training); re-selecting the content penalty with a held-out cold validation split (would need Shivam's approval, see the process note above); report content_only as the cold-start result for the fold-in API.

### 2026-11-25: item-to-item neighbours and hybrids (blend with the content-only score)
Code: `task2_recsys/hybrid.py` (`ItemKNN`, `Blend`), driver `python -m task2_recsys.run_experiments hybrids` (curves in `results/task2_hybrid_curves.json`) and `paired-hybrid`. 

Methods: `item_knn` = sum of item-item cosine similarity (over users who liked each item) to the user's liked train items; cold items have no likes so score 0. `hybrid_bpr_content` = z(BPR seed model) + alpha * z(content_only). `hybrid_pop_content` = z(popularity) + alpha * z(content_only). The z-score is per user over the candidate set being ranked, so different score scales are comparable.

**Tuning protocol (fixed before looking at results):** no cold validation split exists, so the 20,000 cold queries were split 50/50 at random (seed 258) into half A (tuning) and half B (reporting); warm side of tuning = a fixed 4,000-user sample of warm validation. Rule: choose alpha maximizing (warm-val NDCG@10 / popularity's 0.0128) + (cold half-A NDCG@10 / content_only's 0.1212). Alpha grid {0, 0.1, 0.25, 0.5, 1, 2, 4}. Selected: **alpha 1.0 for hybrid_bpr_content (mean over 3 BPR seeds), alpha 2.0 for hybrid_pop_content.** Caveat: the same cold items occur in both halves (split is by query, not by item), so half B is not fully independent of half A. This is a deviation from "one cold evaluation set"; Shivam and Aditya should be told. Cold results below are on half B (10,000 queries) for every model, so comparisons are fair; the all-20,000-query cold rows stay as logged earlier (experiment `cold`); half-B rows use experiment name `cold_b`.

Alpha curve (tuning data): hybrid_bpr_content warm-val NDCG@10 rises from 0.0107 (alpha 0) to 0.0117 (alpha 0.5), falls to 0.0033 at alpha 4, while cold-A rises 0.0440 to 0.1195; hybrid_pop_content: warm-val 0.0128 (alpha 0), 0.0139 at alpha 2, 0.0131 at 4; cold-A is 0.1212 for every alpha > 0 (see below).

Warm TEST (16,021 users):

| Model | HR@10 | NDCG@10 | Pairwise |
| --- | --- | --- | --- |
| popularity | 0.0239 | 0.0115 | 0.7365 |
| item_knn | 0.0073 [0.0060, 0.0086] | 0.0041 [0.0033, 0.0050] | 0.6713 |
| bpr_content | 0.0222 | 0.0106 | 0.7100 |
| hybrid_bpr_content | 0.0223 | 0.0109 | 0.7274 |
| **hybrid_pop_content** | **0.0263 [0.0238, 0.0288]** | **0.0125 [0.0113, 0.0138]** | **0.7390 [0.7345, 0.7436]** |

Cold HALF B (10,000 queries):

| Model | HR@10 | NDCG@10 | Pairwise |
| --- | --- | --- | --- |
| popularity | 0.1065 | 0.0469 | 0.5000 |
| item_knn | 0.1065 | 0.0469 | 0.5000 |
| bpr | 0.0992 | 0.0447 | 0.5000 |
| bpr_content | 0.1867 | 0.0931 | 0.5933 |
| content_only | 0.2397 | 0.1220 | 0.6445 |
| hybrid_bpr_content | 0.1982 [0.1902, 0.2059] | 0.0997 | 0.6074 |
| hybrid_pop_content | 0.2397 [0.2315, 0.2484] | 0.1220 | 0.6445 |

Paired bootstrap (same users, difference first minus second, 95% CI):

| Protocol | Metric | hybrid_pop_content minus | Difference [CI] |
| --- | --- | --- | --- |
| warm test | NDCG@10 | popularity | +0.0010 [+0.0006, +0.0015] |
| warm test | HR@10 | popularity | +0.0024 [+0.0012, +0.0036] |
| warm test | pairwise | popularity | +0.0025 [-0.0022, +0.0073] (includes 0) |
| warm test | NDCG@10 | bpr | +0.0020 [+0.0012, +0.0027] |
| warm test | pairwise | bpr | +0.0510 [+0.0472, +0.0549] |
| warm test | NDCG@10 | bpr_content | +0.0019 [+0.0012, +0.0025] |
| cold half B | HR@10 | bpr_content | +0.0530 [+0.0433, +0.0629] |
| cold half B | pairwise | bpr_content | +0.0512 [+0.0444, +0.0580] |

What the numbers support:
- **hybrid_pop_content is the best model on both protocols**: on warm it beats popularity, BPR and bpr_content on HR@10 and NDCG@10 (all paired intervals exclude 0; the gain over popularity is small, +0.0010 NDCG@10, about 9% relative); on cold it beats bpr_content by a wide margin and equals content_only. It is the only method that is not beaten by popularity on warm.
- **On cold, hybrid_pop_content is content_only by construction**: popularity is constant over the cold candidates (all zero), so its z-score is 0 and only the content term ranks; the identical rows are expected, not a coincidence. All the cold-start gain therefore comes from the content similarity, and all the warm gain over popularity from adding the content term to the popularity prior.
- hybrid_bpr_content improves BPR on pairwise (0.727 vs 0.688) and a little on cold (0.198 vs 0.187), but is not better than hybrid_pop_content anywhere.
- item_knn is weak: warm NDCG@10 0.0041 (worse than BPR and popularity) and chance on cold. Likely the interaction signal is too sparse for neighbour counts (median 7 likes per user); not investigated further.
- The earlier hypothesis that a "popularity prior plus content" model would match both situations is supported.

Caveats: alpha was selected on a 4,000-user warm sample and cold half A; one alpha selected for the whole population; the warm gain over popularity is small; pairwise accuracy of the blend vs popularity is not distinguishable; non-standard names (`item_knn`, `hybrid_*`, `cold_b`, `bpr_content_sqrtn`) need adding to `shared/results.py` by Aditya or Shivam.

### 2026-11-25: log-popularity blend, and a metric that caught a bad recommender
**Why this was needed.** The first API used `hybrid_pop_content` (the model our accuracy numbers picked). Its actual recommendations were almost the same for everyone: "to die for crock pot roast" was the top result for an eggplant-parmesan user, a chocolate-chip-cookie user and a chicken-tikka user; the eggplant user was offered brownies. Cause: the popularity part uses raw like counts, whose heavy tail survives z-scoring (the most-liked recipes reach about +38), so it swamps the content term. The accuracy metrics did not catch this at all. Process lesson: accuracy on "what will this user cook next?" does not measure "is this a good 'try these' list"; the example recommendations should have been inspected before choosing the model for the app.

**New measurement** (`personalization()` in run_experiments.py): over 500 validation users' top-10 lists, `distinct_share` = distinct recipes / total slots (1.0 = everyone gets different recipes, 0.002 = everyone gets the same 10) and `popular_share` = share of recommended slots that are in the 50 most-liked recipes overall.

| Model | distinct_share | popular_share |
| --- | --- | --- |
| popularity | 0.004 | 1.000 |
| bpr (seed 1) | 0.024 | 0.960 |
| bpr_content (seed 1) | 0.020 | 0.971 |
| hybrid_bpr_content, alpha 1 | 0.081 | 0.815 |
| hybrid_pop_content, alpha 2 (raw count; the first API) | 0.007 | 0.999 |
| hybrid_logpop_content, alpha 0.25 (validation-rule choice) | 0.017 | 0.988 |
| hybrid_logpop_content, alpha 1.0 | 0.206 | 0.438 |
| hybrid_logpop_content, alpha 2.0 | 0.371 | 0.150 |
| hybrid_logpop_content, alpha 4.0 | 0.453 | 0.055 |
| content_only | 0.487 | 0.011 |

**Important finding: every accurate model here is barely personalized.** BPR and bpr_content put 96 to 97% of their recommended slots inside the 50 most-liked recipes, which is why they barely beat popularity on the warm protocol: they are mostly reproducing it. Only models dominated by the content term produce varied lists.

**log(1 + count) blend** (`python -m task2_recsys.run_experiments hybrid-logpop`, curves in `results/task2_hybrid_logpop_curves.json`), same protocol and same pre-committed rule as before. Alpha curve (warm-val NDCG@10 / cold-A / rule): 0.0 -> 0.0128 / 0.0469 / 1.387; 0.25 -> 0.0139 / 0.1212 / **2.083 (rule winner)**; 0.5 -> 0.0119; 1.0 -> 0.0076; 2.0 -> 0.0039; 4.0 -> 0.0023. Test results for the rule's alpha 0.25: warm HR@10 0.0262, NDCG@10 0.0129, pairwise 0.7595 (slightly better than the raw-count blend's 0.0125 / 0.7390 and popularity's 0.0115 / 0.7365); cold half-B identical to content_only (0.2397 / 0.1220), as expected since popularity is constant across cold candidates.

**Decision for the app (a judgment call, stated openly).** The validation rule picks alpha 0.25, which is still 99% popular recipes: accurate but not a "try these" feature. The app therefore uses **alpha 2.0** (`APP_ALPHA` in artifacts.py), chosen from the personalization table and the example lists, not from the accuracy rule. At alpha 2.0 the same three users now get: eggplant parmesan variants and oven-fried eggplant; soft-batch and double-chocolate cookie recipes; tandoori and Indian spiced chicken. Cost: warm next-recipe accuracy drops (warm-val NDCG@10 0.0039 vs 0.0139 at alpha 0.25), while cold-start accuracy is unaffected (0.1212 at every alpha > 0). The reported model comparison still uses the rule-selected configurations; the app's alpha is a product choice and must be described as such in the notebook.

**API status:** `task2_recsys/api.py` + `artifacts.py` (saved: recipe_names.json, item_content_tfidf.npz, api_items.npz, api_meta.json). `recommend_similar` returns the documented keys, runs in about 5 ms (budget 2 s), returns [] for unknown or empty input, excludes liked and `exclude_ids`, and uses `shared.diet.passes_diet` if it exists. Tests: 120 pass, including one that fails if two different liked sets produce the same list.

**Still open:** whether alpha 2.0 or content_only (alpha -> infinity) is the better app default; their example lists are similar, and content_only is simpler to explain but has no popularity prior to break ties among equally similar recipes.

### 2026-11-25: blend vs content_only for the app (decided: blend)
Both at the app setting (blend = z(log(1+likes)) + 2.0 * z(cosine)); warm TEST all users, cold half B, paired bootstrap on the same users.

| Metric | blend | content_only | blend - content_only [95% CI] |
| --- | --- | --- | --- |
| warm HR@10 | 0.0081 | 0.0033 | +0.0047 [+0.0036, +0.0060] |
| warm NDCG@10 | 0.0041 | 0.0015 | +0.0026 [+0.0020, +0.0033] |
| warm pairwise | 0.7294 | 0.6394 | +0.0900 [+0.0872, +0.0927] |
| cold HR@10 | 0.2397 | 0.2397 | 0.0000 (exact tie) |
| cold pairwise | 0.6445 | 0.6445 | 0.0000 (exact tie) |
| distinct_share | 0.371 | 0.487 | content_only more varied |
| popular_share | 0.150 | 0.011 | |

The blend is better on every warm metric (all intervals exclude 0) and exactly equal on cold - expected, because popularity is constant across the 100 cold candidates, so it cancels in the ranking and only the content term orders them. The small popularity prior therefore only acts as a tie-breaker among similar recipes; it costs some list variety. **Decision: the app keeps the blend (no code change; this is what api.py already does).** Note for the notebook: at the app's alpha 2.0 the blend's warm HR@10 is 0.0081 vs 0.0262 at the rule-selected alpha 0.25 - the price of personalized lists, and both numbers should be shown.

### 2026-11-25: sweep of the four app-side profile options (requested by Aditi) - mostly NEGATIVE results
Implemented (all configurable, `ContentProfile` in models.py and `UserAlphaBlend` in hybrid.py):
1. **Recency weighting** of the user's likes: weight = `decay ** recency_rank` (0 = most recent).
2. **Per-user alpha**: `alpha_u = 2.0 * (likes_u / median) ** gamma`, clipped to [alpha/4, 4*alpha].
3. **Cap**: use only the user's `cap` most recent likes.
4. **Nutrition**: 7 nutrients + log(1 + minutes), clipped at the 99th percentile (minutes has int32 sentinels) and standardized, unit-normalized and concatenated to the TF-IDF block with weight `nut_weight`. All 37,851 Task 2 items have complete nutrition (they are all Food.com rows), so nothing is imputed.

Run: `python -m task2_recsys.run_experiments profile-sweep` (rows in `results/task2_profile_sweep.json`). Greedy, in the requested order, starting from the current app model (log-pop blend, alpha 2.0). **Selection rule fixed in advance:** decay, cap and nut_weight change the user profile, so they are chosen by **cold half-A NDCG@10** (held out, and the protocol that actually tests a profile); gamma cannot be judged on cold at all - popularity is constant across the 100 cold candidates, so it cancels from the ranking and alpha has no effect there (visible as an identical 0.1212 for every gamma) - so gamma is chosen by **warm validation NDCG@10**. Ties go to the default. Personalization is reported, never optimized.

| Step | Value | warm-val NDCG@10 | cold-A NDCG@10 | distinct_share | popular_share |
| --- | --- | --- | --- | --- | --- |
| baseline | - | 0.0039 | 0.1212 | 0.371 | 0.150 |
| decay | **1.0 (selected)** | 0.0039 | **0.1212** | 0.371 | 0.150 |
| decay | 0.99 | 0.0040 | 0.1209 | 0.375 | 0.148 |
| decay | 0.95 | 0.0039 | 0.1175 | 0.394 | 0.134 |
| decay | 0.9 | 0.0048 | 0.1137 | 0.444 | 0.119 |
| decay | 0.8 | 0.0047 | 0.1048 | 0.552 | 0.080 |
| gamma | **0.0 (selected)** | **0.0039** | 0.1212 | 0.371 | 0.150 |
| gamma | 0.25 | 0.0037 | 0.1212 | 0.378 | 0.107 |
| gamma | 0.5 | 0.0037 | 0.1212 | 0.377 | 0.098 |
| cap | **None (selected)** | 0.0039 | **0.1212** | 0.371 | 0.150 |
| cap | 50 | 0.0039 | 0.1193 | 0.379 | 0.144 |
| cap | 20 | 0.0037 | 0.1137 | 0.402 | 0.130 |
| cap | 10 | 0.0040 | 0.1061 | 0.463 | 0.106 |
| cap | 5 | 0.0042 | 0.0965 | 0.566 | 0.075 |
| nut_weight | 0.0 | 0.0039 | 0.1212 | 0.371 | 0.150 |
| nut_weight | **0.1 (selected)** | 0.0039 | **0.1217** | 0.370 | 0.152 |
| nut_weight | 0.25 | 0.0042 | 0.1188 | 0.347 | 0.190 |
| nut_weight | 0.5 | 0.0075 | 0.1060 | 0.213 | 0.378 |
| nut_weight | 1.0 | 0.0086 | 0.0867 | 0.086 | 0.578 |

Selected profile: decay 1.0, gamma 0.0, cap None, nut_weight 0.1 - i.e. **three of the four options were not adopted, and the fourth changes almost nothing**: warm test HR@10 0.0081 and cold half-B HR@10 0.2397 -> 0.2402 (NDCG@10 0.1220 -> 0.1223).

What the numbers support:
- **Recency weighting and capping make cold-start accuracy worse, monotonically** (cold-A 0.1212 -> 0.1048 as decay goes 1.0 -> 0.8; 0.1212 -> 0.0965 as cap goes None -> 5). Using a user's whole history gives a better profile than a recent slice. Plausible reason (untested): with a median of 7 likes per user, dropping or down-weighting any of them mostly removes signal; cooking taste may also be stable rather than drifting.
- **Both options do increase list variety a lot** (distinct_share 0.371 -> 0.552 at decay 0.8, -> 0.566 at cap 5). So they are available as a product lever, at a measured cost in cold-start accuracy, not as an accuracy improvement.
- **Per-user alpha does nothing useful**: gamma > 0 slightly lowers warm validation and cannot affect cold. It does cut popular_share (0.150 -> 0.098), i.e. it mainly leans away from popularity for heavy users.
- **Nutrition is a dead end as a similarity signal.** nut_weight 0.1 is a rounding-level gain (+0.0005 cold-A); at 0.5 and 1.0 cold accuracy collapses while warm accuracy rises (0.0086) and popular_share jumps to 0.578 - the nutrition block is dense and similar for most recipes, so it dilutes the discriminative TF-IDF signal and lets popularity dominate again. Same pattern as everywhere else in this task: **higher warm accuracy keeps turning out to mean "closer to popularity".**
- The recurring lesson across every experiment: on this data the warm next-recipe protocol rewards popularity, so it cannot be used to tune a "try these" feature.

Caveats: greedy sweep, so interactions between the four options are untested (e.g. recency with a cap); one alpha base (2.0); gamma's functional form is one choice among many; nutrition is Food.com's own per-serving estimate with inconsistent serving sizes (docs/data_notes.md), so a weak result here does not prove nutrition is uninformative in general.

Decision needed from Aditi: adopt the rule's pick (nut_weight 0.1, negligible) and keep the simple profile, or deliberately trade cold accuracy for list variety (e.g. decay 0.9 or cap 10) as a product choice.

### 2026-11-26: how much better than the baseline? (paired, same users; profile = nut_weight 0.1, the accurate version)
Two versions of our method must be reported separately, because the blend weight is set differently for the measured comparison and for the app: **rule alpha 0.25** (chosen by the validation rule) and **app alpha 2.0** (chosen for personalization). Baseline = BPR, mean of 3 seeds, per-user values.

| Protocol | Metric | BPR | app (a=2) | rule (a=0.25) | app - BPR [95% CI] | rule - BPR [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| warm test | HR@10 | 0.0221 | 0.0081 | 0.0263 | -0.0140 [-0.0164, -0.0118] | +0.0042 [+0.0025, +0.0060] |
| warm test | NDCG@10 | 0.0106 | 0.0041 | 0.0129 | -0.0064 [-0.0076, -0.0053] | +0.0023 [+0.0013, +0.0033] |
| warm test | pairwise | 0.6881 | 0.7303 | 0.7596 | +0.0423 [+0.0383, +0.0462] | +0.0716 [+0.0680, +0.0748] |
| cold half B | HR@10 | 0.0992 | 0.2402 | 0.2402 | +0.1410 [+0.1331, +0.1499] | +0.1410 [+0.1331, +0.1499] |
| cold half B | NDCG@10 | 0.0447 | 0.1223 | 0.1223 | +0.0776 [+0.0730, +0.0826] | +0.0776 [+0.0730, +0.0826] |
| cold half B | pairwise | 0.5000 | 0.6462 | 0.6462 | +0.1462 [+0.1397, +0.1525] | +0.1462 [+0.1397, +0.1525] |

Personalization (500 validation users): BPR distinct 0.024 / popular 0.960; app 0.370 / 0.152; rule 0.017 / 0.989.

Relative to BPR: rule alpha 0.25 is **+19% HR@10 and +22% NDCG@10 on warm** and **+142% HR@10, +174% NDCG@10 on cold**, every interval excluding 0 - it beats the baseline on all six measures, and also beats popularity (warm HR@10 0.0239, NDCG@10 0.0115; cold HR@10 0.1065). The app's alpha 2.0 has the identical cold advantage (alpha does not change the cold ranking) and a better warm pairwise accuracy, but is **63% worse than BPR on warm HR@10**; that is the measured price of personalized lists. Both are the same model with one weight changed, and the notebook must show both rows rather than only the flattering one.

### 2026-11-26: strategy change that DID work - nearest liked recipes instead of one averaged profile
Idea: the profile averaged everything a user liked, which blurs a user with several unrelated tastes (eggplant parmesan plus cookies averages to neither). `MaxSimContent` instead scores a candidate by the **mean of its top-`m` cosine similarities to the user's liked recipes** (m = 1 is the single nearest like). Only the 200 most recent likes are used, to bound cost.

Selected on cold half A (the pre-committed rule for profile changes), with nut_weight 0.1 kept:

| m | cold-A NDCG@10 | cold-A HR@10 |
| --- | --- | --- |
| average profile (current) | 0.1217 | 0.2392 |
| 1 | 0.1189 | 0.2341 |
| 3 | 0.1317 | 0.2542 |
| 5 | 0.1335 | 0.2567 |
| **10 (selected)** | **0.1354** | **0.2602** |
| 20 | 0.1333 | 0.2575 |
| 50 | 0.1264 | 0.2471 |

Reported on cold half B (untouched during this selection): HR@10 **0.2402 -> 0.2627**, NDCG@10 **0.1223 -> 0.1362** (paired +0.0139 [+0.0104, +0.0177]), pairwise 0.6462 -> 0.6665. Personalization improves too (distinct_share 0.370 -> 0.429, popular_share 0.152 -> 0.126). m = 1 is worse than averaging: a single nearest like is too noisy.

**Where the gain comes from (verified, not assumed).** Split cold half B by how many likes the user has in train:

| likes in train | queries | average | max-sim top-10 | paired difference |
| --- | --- | --- | --- | --- |
| <= 10 | 1,690 | 0.1344 | 0.1344 | +0.0000 (scores identical for 100% of these queries) |
| 11-20 | 955 | 0.1551 | 0.1551 | +0.0000 [-0.0044, +0.0047] |
| 21-50 | 1,466 | 0.1388 | 0.1518 | +0.0130 [+0.0059, +0.0199] |
| > 50 | 5,889 | 0.1094 | 0.1297 | +0.0203 [+0.0149, +0.0259] |

With `m` or fewer liked recipes the two methods are the *same calculation* (the mean of all similarities is proportional to the similarity to the mean profile), so the entire improvement comes from users with more than 20 likes. The cold query set over-represents such users (5,889 of 10,000 queries come from users with >50 likes), because having more likes makes it likelier that one of them is a held-out cold item. **Consequence for the app:** a user who picks 10 or fewer recipes gets exactly the old behaviour; the change only affects long histories. Worth stating plainly rather than claiming a general gain.

Adopted: `api.py` and `artifacts.py` now use top-m = 10 with nut_weight 0.1 (`APP_TOP_M`, `APP_NUT_WEIGHT`). API latency 16 ms for 2 liked recipes, 35 ms for 12 (budget 2 s); 120 tests pass. With 12 mixed likes the top 4 now mixes cookie and eggplant recipes rather than collapsing to one taste.

**Correction to an earlier claim in this file.** Earlier entries argued the warm protocol "does not match the app's task". That was overstated: the warm protocol *is* leave-one-out from the user's other likes, which is exactly the app's question. So the app's alpha 2.0 genuinely is worse at predicting the next recipe (warm HR@10 0.0081 vs 0.0263). The case for alpha 2.0 rests on the example lists and on list variety, not on a protocol mismatch, and the notebook must say it that way.

### 2026-11-26: is the ingredient signal handled the best way? (Aditi's concern - four axes tested)
Scored with max-sim top-10 on cold half A (the pre-committed rule for profile changes), nutrition 0.1 kept, half B untouched. Script: scratchpad `ingr.py` (not yet a repo file).

**First, how much weight do ingredients actually get?** In the current vector, each recipe's squared length is **60.4% ingredients, 39.6% tags** (median 62 / 38) even though recipes carry 19.5 tags against 6.8 core ingredients on average: the ingredient vocabulary is 6,752 against 498 tags, so ingredient terms get much higher IDF. An earlier worry of mine that tags might swamp ingredients was wrong, and this measurement is what showed it.

| Axis | Variant | cold-A NDCG@10 | cold-A HR@10 |
| --- | --- | --- | --- |
| (A) block weight | ingredients only | 0.1067 | 0.2158 |
| | tags only | 0.1171 | 0.2338 |
| | tag 0.5 | 0.1205 | 0.2373 |
| | tag 0.8 (~ current ratio) | 0.1340 | 0.2613 |
| | tag 1.0 | 0.1340 | 0.2595 |
| | tag 2.0 | 0.1236 | 0.2425 |
| | **current joint normalization** | **0.1354** | 0.2602 |
| (B) which list | **core ingredients (staples removed, current)** | **0.1340** | 0.2613 |
| | all ingredients (staples included) | 0.1313 | 0.2544 |
| | core and all as two blocks | 0.1305 | 0.2529 |
| (C) rarity weighting | **log IDF (current)** | **0.1340** | 0.2613 |
| | BM25 IDF | 0.1340 | 0.2612 |
| | sqrt of log IDF | 0.1297 | 0.2522 |
| | **no IDF at all** | **0.1137** | 0.2221 |
| (D) vocabulary cutoff | keep all 4,953 used ingredients (current) | 0.1340 | 0.2613 |
| | keep those in >= 10 recipes (1,683) | 0.1336 | 0.2604 |
| | keep those in >= 25 recipes (997) | 0.1345 | 0.2624 |
| | keep those in >= 50 recipes (616) | 0.1323 | 0.2580 |

Conclusions:
- **The instinct that ingredient weighting matters a lot is right, and it is already doing the work: removing rarity weighting (IDF) costs 16% of cold NDCG@10** (0.1340 -> 0.1137). Rare ingredients carrying more weight than common ones is the single most important choice in this vector.
- **But ingredients alone are a weaker signal than tags alone for cold start** (0.1067 vs 0.1171), and both together are much better than either (0.1354). This contradicts the intuition that ingredients are the dominant signal; the tags ("italian", "cookies-and-brownies", "main-dish") carry dish-type information that the ingredient list alone does not. Consistent with the learned model's ablation, where tags-only also beat ingredients-only (cold HR@10 0.175 vs 0.149).
- **Every other choice is already at or near the optimum**: the current implicit 60/40 block split is the best of the weights tried, core ingredients beat including staples, log IDF beats the alternatives (BM25 ties), and pruning rare ingredients changes nothing beyond noise (the +0.0005 at >= 25 is not worth a vocabulary change).
- Nothing was adopted from this sweep: the existing handling wins.

**The one genuinely untested ingredient idea left: soft matching.** Every variant above treats "cheddar" and "parmesan" as unrelated tokens; a recipe matches only on exact shared ingredients. Shivam trains a Word2Vec ingredient model for Task 1 precisely to make near-matches count. Using those vectors (or ingredient co-occurrence) to let similar ingredients partly match is the remaining upgrade on this axis, and it is also the largest piece of work left on the modelling side.

### 2026-11-26: soft ingredient matching (near matches count) - NEGATIVE result
Shivam's Task 1 Word2Vec does not exist yet (`task1_retrieval/` is still empty), so a model was trained here: gensim Word2Vec over the ingredient lists of all 481,390 recipes (each recipe is one "sentence"), dim 100, window 50, skip-gram, min_count 5, seed 258, 19 s to train, vocabulary 6,751. This uses recipe **content only**, never interactions, so a cold recipe's ingredients are legitimately visible. Sanity check of neighbours: `cheddar cheese` -> sharp / old / mild cheddar, colby; `chicken breast` -> chicken tender, thigh, cutlet; `eggplant` -> japanese eggplant, globe eggplant; but `cinnamon` -> sun cranberry, baking ammonia (noise for infrequent ingredients). Tuned on cold half A with max-sim top-10, tag 0.8, nutrition 0.1.

| Variant | cold-A NDCG@10 | HR@10 | vs exact |
| --- | --- | --- | --- |
| **exact matching (current)** | **0.1340** | 0.2613 | - |
| + embedding block, weight 0.25 | 0.1334 | 0.2599 | -0.0006 |
| + embedding block, weight 0.5 | 0.1321 | 0.2555 | -0.0019 |
| + embedding block, weight 1.0 | 0.1270 | 0.2463 | -0.0070 |
| + embedding block, weight 2.0 | 0.1090 | 0.2143 | -0.0250 |
| embeddings replacing exact | 0.1248 | 0.2442 | -0.0092 |
| query expansion, top-3 neighbours, sim^2 | 0.1222 | 0.2314 | -0.0118 |
| query expansion, top-3, sim^4 | 0.1272 | 0.2427 | -0.0067 |
| query expansion, top-5, sim^2 | 0.1196 | 0.2258 | -0.0144 |
| query expansion, top-5, sim^4 | 0.1237 | 0.2359 | -0.0103 |

Every soft variant is worse, and monotonically worse the more weight soft matching gets. Nothing adopted.

Hypotheses for why (NOT tested):
1. `shared/text.py` already merges most true synonyms (`catsup`->`ketchup`, `scallion`->`green onion`, and the prep-word rules collapse `ground beef`->`beef`), so the remaining Word2Vec neighbours are largely either redundant variants of the same ingredient or noise for infrequent ones.
2. The cold protocol asks the model to pick the one true recipe out of 100 *other cold recipes*. Exact overlap on a rare ingredient is a sharp discriminator; letting near matches count makes genuinely different recipes look similar, which costs more than it gains. Soft matching is designed for the opposite problem (Task 1: a typed pantry where near-misses should count), so a result that it helps there and hurts here is coherent, and worth stating in the write-up as a contrast between the two tasks.

With this the ingredient-handling question is closed on the axes available in this data: block weight, which ingredient list, rarity weighting, vocabulary pruning and soft matching were all tested, and the existing exact IDF-weighted core-ingredient vector (combined with tags) is the best of them.

### 2026-11-26: Word2Vec applied anyway, at the weight that costs nothing (Aditi's decision)
Aditi asked for soft matching to be applied despite the negative sweep above. Before wiring it in, the mildest setting was tested properly on cold half B with the real `ContentProfile` assembly (joint ingredient+tag TF-IDF, nutrition 0.1, max-sim top-10), rather than relying on the half-A sweep:

| Metric | exact | + Word2Vec block at 0.25 | paired difference [95% CI] | verdict |
| --- | --- | --- | --- | --- |
| cold-B NDCG@10 | 0.1362 | 0.1369 | +0.0007 [-0.0006, +0.0018] | indistinguishable |
| cold-B HR@10 | 0.2627 | 0.2629 | +0.0002 [-0.0030, +0.0034] | indistinguishable |
| cold-B pairwise | 0.6665 | 0.6682 | +0.0017 [+0.0008, +0.0027] | slightly better |

So at weight 0.25 soft matching is free: neutral on hit rate and NDCG, a small real gain on pairwise accuracy. **Adopted at 0.25** (`APP_EMB_WEIGHT` in artifacts.py). The earlier negative result stands for larger weights - at 1.0 it costs 0.0070 NDCG@10 and at 2.0 it costs 0.0250 - so the sweep is still the honest headline: soft matching does not help this task, and only a small amount of it is harmless.

Now a repo file: `task2_recsys/w2v.py` (`python -m task2_recsys.w2v` trains and saves `models/task2/ingredient_w2v.model`; `load_vectors`, `neighbours`). Content only, no interactions, so cold recipes' ingredients are legitimately visible. Swap in Shivam's Task 1 model when it exists.

**Where soft matching clearly does earn its place: the explanations.** `recommend_similar` now falls back to near matches when a recommendation has fewer than 5 exactly shared ingredients, written as `"pasta sauce (like marinara sauce)"` or `"garlic (like garlic powder)"`, using neighbours above 0.6 similarity. 23 of 60 recommendations for an eggplant-parmesan user use at least one. This keeps the documented return keys unchanged (still `list[str]`) and makes the explanation useful for recommendations that match on type rather than on exact ingredients. Covered by a test that every near-match string names two real ingredients. API latency 47 ms for 2 liked recipes (budget 2 s); 121 tests pass.

### 2026-11-26: a correction that reframes the whole task, and the final choice of the blend weight
**The correction.** Several entries above argued that the warm protocol "does not match the app's task", and I used that to justify setting the app's blend weight by inspection rather than by the metric. That argument was wrong. The warm protocol *is* leave-one-out from the user's own likes, which is exactly the question the app asks. So a model that scores worse on warm really is worse at the stated predictive task, and the app's weight of 2.0 cannot be defended on the grounds that the metric measures the wrong thing. Aditi pushed back on this directly ("thats the problem statement") and was right to.

**Re-selecting the weight against the final content vector.** Because the content vector changed (nutrition 0.1, Word2Vec 0.25, top-10 nearest-liked rather than one averaged profile), alpha was re-selected from scratch with the same pre-committed rule: maximize (warm-val NDCG@10 / popularity's) + (cold half-A NDCG@10 / content-only's). Run: `python -m task2_recsys.run_experiments app-alpha`, rows in `results/task2_app_alpha.json`. Reference points: popularity-only warm-val NDCG@10 0.0106, content-only cold-A 0.1359.

| alpha | warm-val NDCG@10 | cold-A NDCG@10 | rule | distinct_share | popular_share |
| --- | --- | --- | --- | --- | --- |
| **0.1 (rule winner)** | **0.0114** | 0.1359 | **2.078** | 0.006 | 1.000 |
| 0.25 | 0.0111 | 0.1359 | 2.048 | 0.018 | 0.988 |
| 0.5 | 0.0110 | 0.1359 | 2.034 | 0.065 | 0.840 |
| 1.0 | 0.0078 | 0.1359 | 1.733 | 0.206 | 0.437 |
| 2.0 | 0.0038 | 0.1359 | 1.361 | 0.413 | 0.145 |

Cold NDCG@10 is **identical (0.1359) at every alpha above 0**, because popularity is constant across the 99 cold candidates and so cancels from the ranking. The rule is therefore decided entirely by warm accuracy, and warm accuracy monotonically prefers whatever is closest to pure popularity. At the rule's winner (0.1) **100% of recommended slots come from the 50 most-liked recipes overall**: the most accurate setting is a model that effectively ignores what the user liked.

**Decision (Aditi, after seeing this table): keep alpha 2.0 and prioritise personalization.** This is an explicit choice to give up 0.0076 warm NDCG@10 - two thirds of the achievable warm score - in exchange for lists that are about 69x more varied (distinct_share 0.413 vs 0.006). It is a product judgment taken *against* the stated metric, not a win on it, and the notebook presents it that way, with the full alpha table so a reader can see exactly what was traded. The measured model comparison against the baseline continues to use the rule-selected configurations, so the baseline comparison is unaffected by this choice.

### 2026-11-26: does the shipped model actually vary by genre? (qualitative check, measured)
Nine seed genres, two seed recipes each, top-5 from `recommend_similar`.

**Variety: complete separation.** Across all 36 genre pairs the top-5 lists share **0.00 recipes on average (max 0)**, and all 45 recommendation slots across the nine genres are distinct recipes. On-genre behaviour is good: spaghetti -> spaghetti sauces, pizza sauce, lasagne; chocolate cake -> chocolate cakes and snack cakes; pancakes -> pancakes and waffles; lentil soup -> lentil soups and lentil salad; stir fry -> stir-fried chicken, cashew pork; grilled steak -> steak marinades; salmon -> salmon patties and seared salmon.

**Two failures, both the same mechanism** (these are the failure cases the notebook is required to show):
- *Indian curry* (seeds: winnipeg chicken curry, coconut chicken curry): 3 of 5 recommendations are generic chicken-breast dishes - "easy garlic chicken breasts", "crock pot chicken paprika", "chicken breasts with rosemary" - matched on `salt pepper, chicken breast`.
- *Mexican* (seeds: impossible taco pie, bulk taco seasoning mix): returns `greek seasoning spice` among taco seasonings, matched on `beef bouillon granule, cornstarch`.

In both, the dish's defining character lives in a spice blend that `shared/text.py` flattened (the prep-word rules collapse `ground cumin` -> `cumin`, `dry mustard` -> `mustard`, and so on) or in a cuisine tag the seed recipes do not carry, so similarity falls back on generic pantry items that say nothing about cuisine. This is the structural limit of exact ingredient-overlap similarity on this data, consistent with the soft-matching result above (near-matching could not fix it either), and it belongs in the notebook's honest-limits section rather than being presented as a bug.

### 2026-11-26: deliverables state
- `notebooks/aditi_task2.ipynb` written (43 cells): context and predictive-task framing, dataset summary, model formulas, hyperparameter table, training curves, main warm/cold results with CIs, paired tests, HR@k curves for k=1..50, activity-bucket chart, ablation table, the alpha trade-off table and personalization measurements, worked examples including both failures, and the written discussion with limits. Numbers are read from `results/results.jsonl` and `results/task2_figures.json`; no training is re-run in the notebook.
- `task2_recsys/make_figures.py` precomputes the plot data (HR@k curves, buckets, genre check). The final model's warm curve uses a 4,000-user sample because it scores one user at a time; stated in the notebook.
- Still to do: notebook execution check, telling Aditya about the non-standard names (`bpr_content_sqrtn`, `item_knn`, `hybrid_*`, `hybrid_final`, experiment `cold_b`) and Shivam about the cold-half tuning workaround, the optional rating-prediction task, and the video.
- Nothing has been committed to git.

### 2026-11-26: is the warm metric too strict? relaxed ("same dish") relevance - NEGATIVE result
New repo file `task2_recsys/relaxed_eval.py` (`python -m task2_recsys.relaxed_eval`), rows in `results/task2_relaxed_eval.json`, 3 new unit tests (24 pass in `task2_recsys/tests`).

**The question.** Warm is leave-one-out with exactly ONE relevant item, so recommending a near-duplicate of the held-out recipe scores zero. If that strictness is what keeps warm HR@10 near 0.024 for everything, then relaxing relevance should lift the numbers and might change which model wins.

**The rule, and why it comes from names.** Two recipes count as the same dish when the Jaccard overlap of their name tokens is **>= 0.70**, after dropping filler (articles, prepositions, `s`, and the self-praise/convenience words Food.com titles are full of: `best`, `easy`, `ever`, `homemade`, `quick`). Relaxed HR@k = 1 if ANY member of A(h) = {held-out item} u {same-dish items} is in the top k. **Relevance must not use the features the models rank with** (core ingredient ids, tag ids, nutrition, minutes): if it did, the content models would win by construction. Recipe names are the one rich signal no Task 2 model reads. Everything else is the existing warm protocol: test split, mask train positives + the validation item + cold items, ties broken at random with seed 258, and a masked same-dish item can never be credited. 4,000-user sample (the same sample `make_figures.py` uses), because the blend scores one user at a time; all four models run on the same users, so the comparison is paired. 15 min.

**Threshold choice.** 0.70 was picked by reading accepted/rejected pairs at four thresholds (all in the JSON):

| tau | mean \|A(h)\| | median | held-out items with any partner | accepts | rejects |
| --- | ---: | ---: | ---: | --- | --- |
| 0.5 | 10.61 | 4 | 77.9% | `chicken enchilada pasta` <-> `chicken pasta bake`; `true lemon chicken` <-> `greek lemon chicken` | `amish friendship bread and starter` <-> `amish white bread` (0.40) |
| 0.6 | 3.71 | 2 | 51.6% | `french dip roast beef for the crock pot` <-> `kittencal s crock pot french dip roast`; `pumpkin and black bean soup` <-> `sheila s black bean soup` | `chilies corn muffins` <-> `dot s corn muffins` (0.50) |
| **0.7 (chosen)** | **1.58** | **1** | **23.2%** | `breakfast tater tot casserole` <-> `tater tot breakfast casserole` (1.00); `garlic lemon chicken breasts` <-> `lemon garlic chicken breasts` (1.00); `leftover ham cabbage casserole` <-> `leftover ham casserole` (0.75) | `chilies corn muffins` <-> `corn muffins` (0.67); `classic cream scones` <-> `cream tea scones` (0.67) |
| 0.8 | 1.22 | 1 | 11.7% | `best banana bread` <-> `best banana bread ever` (1.00) | `amish friendship bread and starter` <-> `amish friendship starter` (0.75) |

0.5 is clearly too loose (`chicken enchilada pasta` and `chicken pasta bake` are not the same dish; a typical acceptance set swells to 10.6 items, which inflates any score). 0.6 still accepts things like `brunswick stew for your crock pot` for a held-out `crock pot beef stew`. 0.7 accepts word-order variants and sub-titled duplicates and rejects same-base-dish-different-dish cases, which is the behaviour we want. **The sensitivity of the headline numbers to tau was not measured** - only tau 0.70 was evaluated against the models - so "the conclusion holds at 0.5 and 0.6 too" is a hypothesis, not a result.

**Results** (4,000 users, test split, means over 3 seeds for bpr / bpr_content; strict column is this file's usual metric recomputed on this sample):

| Model | strict HR@1 | strict HR@5 | strict HR@10 | strict HR@20 | strict HR@50 | relaxed HR@1 | relaxed HR@5 | **relaxed HR@10** | relaxed HR@20 | relaxed HR@50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| popularity | 0.0027 | 0.0160 | 0.0253 | 0.0447 | 0.0790 | 0.0027 | 0.0160 | **0.0267** | 0.0475 | 0.0843 |
| bpr | 0.0028 | 0.0138 | 0.0250 | 0.0413 | 0.0708 | 0.0033 | 0.0148 | **0.0267** | 0.0440 | 0.0753 |
| bpr_content | 0.0029 | 0.0134 | 0.0244 | 0.0401 | 0.0727 | 0.0031 | 0.0144 | **0.0258** | 0.0432 | 0.0775 |
| shipped blend (log-pop + 2.0 x content) | 0.0018 | 0.0073 | 0.0112 | 0.0195 | 0.0348 | 0.0018 | 0.0075 | **0.0118** | 0.0205 | 0.0382 |

Mean acceptance-set size **1.58** (median 1), identical for all four models by construction.

Paired bootstrap against popularity, same users, under both metrics:

| Model | metric | difference vs popularity | 95% CI | excludes 0 |
| --- | --- | ---: | --- | --- |
| bpr | strict HR@10 | -0.0003 | [-0.0032, +0.0028] | no |
| bpr | relaxed HR@10 | -0.0001 | [-0.0031, +0.0032] | no |
| bpr_content | strict HR@10 | -0.0008 | [-0.0037, +0.0022] | no |
| bpr_content | relaxed HR@10 | -0.0009 | [-0.0038, +0.0021] | no |
| blend | strict HR@10 | -0.0140 | [-0.0198, -0.0087] | **yes** |
| blend | relaxed HR@10 | -0.0150 | [-0.0208, -0.0095] | **yes** |

Examples that score 0 strictly and 1 relaxed (from the JSON; bpr_content is seed 1):
- held out: `the best banana bread` | credited: `banana banana bread` (rank 8, J=1.00)
- held out: `best banana bread` | credited: `banana banana bread` (rank 3, J=1.00)
- held out: `homemade chicken pot pie` | credited: `delicious chicken pot pie` (rank 4, J=1.00)
- held out: `best ever chocolate chip cookies` | credited: `easy chocolate chip oatmeal cookies` (rank 7, J=0.75, blend)

**What the numbers support.**
- **Relaxing relevance does not rescue the warm numbers.** HR@10 rises by +0.0014 for popularity, +0.0017 for bpr, +0.0014 for bpr_content, +0.0006 for the blend: a 5 to 7% relative lift on a number that is 0.025. The warm task stays hard after relaxation; the headline is not an artifact of counting only one item.
- **The model ranking does not change at all.** popularity, bpr and bpr_content remain statistically indistinguishable (both paired CIs straddle 0 under both metrics, and the point differences barely move: -0.0008 to -0.0009 for bpr_content). The shipped blend remains significantly *worse* than popularity, and relaxation makes its deficit marginally larger (-0.0140 strict to -0.0150 relaxed), not smaller. So the earlier correction in this file stands: the blend's warm deficit is real and is not a measurement artifact.
- **The lift grows slowly with k** (at HR@50 popularity gains +0.0053, bpr_content +0.0048), which is what a small acceptance set predicts: more slots, more chances to catch a duplicate.
- **Why the lift is small is explained by the data, not by the models**: only **23.2%** of held-out recipes have any same-dish partner in the 37,851-item catalogue at tau 0.70, so for 77% of users relaxed is *identical* to strict by construction. The ceiling on this experiment was set before any model was scored.
- The example that motivated the whole experiment is **not** credited by this rule: `soft batch chocolate chip cookies` vs `ooey gooey chewy chocolate chip cookies` has name Jaccard **0.375**, below every threshold tried. The rule credits tight duplicates (word-order swaps, sub-titles), not the looser "same kind of cookie" case. That is a real limitation of a name-token rule, and it means this experiment tested a narrower version of the hypothesis than the one that prompted it.

**Hypotheses (NOT tested).** (1) A looser rule (tau 0.5 or 0.6) would lift every model more but still not reorder them, because the lift was model-neutral at 0.7. (2) The warm numbers are low for the ordinary reason - 37,851 candidates, a median of 7 likes per user, and one correct answer - rather than because of metric strictness.

**Caveats.**
- **Acceptance-set size is the number to read first:** mean 1.58, median 1. A looser rule raises every score trivially; the 0.5 row above would have put mean \|A\| at 10.6, and any gain there would mostly be an artifact of set size.
- **Name tokens correlate with ingredients.** `chocolate chip cookies` literally contains two ingredient words. The models never see names, so this is not the circular case of grading a model with its own features, but it is **not a clean separation either**: a name-based rule still mildly favours content-based models. The write-up must say that rather than claim independence. (In the event it did not help the content models here - they still lost to popularity - so the residual bias did not change the verdict.)
- **`pairs.parquet` was considered as a second, independent relevance source and dropped.** Coverage sanity line: 22,881 of the 37,851 Task 2 items (60.4%) appear somewhere in the 6.9M pair rows, but only **20,811 pair rows (0.3%)** link two Task 2 items, so most of that coverage points at recipes outside this catalogue. It is also not independent of the name rule: RecipePairs was itself built with a name-IoU >= 0.5 filter plus dietary/nutrition categories, and nutrition *is* a model feature via the blend's `nut_weight`.
- 4,000-user sample, not all 16,021, because the blend scores one user at a time. The strict HR@10 on this sample (popularity 0.0253, bpr 0.0250, bpr_content 0.0244) is close to the full-population test numbers reported earlier (0.0239 / 0.0221 / 0.0222) but not identical; the comparison inside this table is paired and therefore fine, the comparison against the earlier table is not.
- Tie breaking is re-drawn in this script rather than reusing `evaluate_warm`'s draw sequence, so the strict column can differ from a rerun of `evaluate_warm` by tie-break noise.
- Only tau 0.70 was scored against the models. The threshold table measures set sizes and shows example pairs; it does not measure how the model comparison moves with tau.
