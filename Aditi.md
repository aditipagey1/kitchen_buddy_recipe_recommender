# Aditi: Task 2, the "Cooked before, try this" recommender

Role: heavy load (A). Read `complete_guide.md` first for the shared contracts (file formats, function signatures, experiment names). This file is your detailed to-do list.

---

## 1. What you own

| Item | Detail |
| --- | --- |
| Component | The "Cooked before" tab of Kitchen Buddy: user picks recipes they cooked and liked, the app recommends similar recipes |
| Baseline | **BPR** (collaborative only: user and item embeddings plus item bias, interactions only) |
| Actual model | **Feature-augmented BPR** (same model, plus a content term from ingredients and tags) |
| Optional extra rows | Popularity (a few lines, shows the floor); content-only profile model (ablation) |
| Secondary task (optional, after the gate) | Rating prediction: global mean, shrunk averages, bias-only, MF with biases, then GBM-corrected MF with content features |
| Stretch | Helping Shoumik with text-generation training once Task 2 is done |

Your notebook: `notebooks/aditi_task2.ipynb`. Your code: `task2_recsys/`. Your saved models: `models/task2/`.

---

## 2. Inputs you receive (and from whom)

All produced by **Shivam** by the end of Day 2 (see `Shivam.md`). Do not re-split or re-filter data yourself.

| File (in `data/processed/`) | Use |
| --- | --- |
| `splits/task2_train.parquet`, `task2_val.parquet`, `task2_test.parquet` | Warm-start positives (rating >= 4), one held-out validation and one held-out test item per user, by time |
| `splits/task2_cold_items.json`, `task2_cold_test.parquet` | Recipes withheld from training, with the interactions on them |
| `splits/task2_cold_candidates.parquet` | Fixed 99 negative cold items per cold test interaction, so all models face the same candidates |
| `splits/task2_id_maps.json` | `user_id_to_idx`, `recipe_id_to_idx`, `n_users`, `n_items`, `cold_item_idx` |
| `splits/task2_ratings_train/val/test.parquet` | For the optional rating-prediction task |
| `recipes.parquet` | Columns used here: `recipe_id`, `item_idx`, `ingredient_ids`, `core_ingredient_ids`, `tags`, nutrition columns, `minutes`, `n_ingredients` |
| `ingredient_vocab.json`, `tag_vocab.json` | Ids for the content features |

From **Aditya** (by Day 2): `shared/metrics.py`, `shared/results.py`, `shared/plotting.py`.

Until Shivam's files land (Day 1 to 2), build and test the model code on a toy random dataset.

---

## 3. Background in plain words

Think of a waiter who knows regulars. Given what a customer has ordered and liked before, the waiter suggests a dish they have not tried.

* **Baseline BPR:** every person and every recipe gets a hidden "taste vector". A recipe fits a person when their vectors line up. The model learns the vectors by being shown that a liked recipe should score higher than a random recipe the person did not like. It knows a recipe only through who liked it.
* **Actual model:** a recipe's vector is its own learned vector **plus** a vector computed from what is in it (ingredients and tags). *Analogy:* a new cook has no track record, so you judge them by their resume; as reviews arrive, the track record counts more. A recipe with no ratings still gets a sensible vector.

Formulas:

```
baseline:   score(u, i) = b_i + gamma_u . e_i
actual:     score(u, i) = (b_i + w . x_i) + gamma_u . (e_i + W x_i)
```

* `x_i` = pooled content features of recipe i.
* `e_i` = free item embedding; `gamma_u` = user embedding; `W` and `w` = learned projections.
* If W and w are zero, the actual model is exactly the baseline. That is the "nested" property that makes the comparison fair.
* A user bias is irrelevant for ranking within one user, so omit it for ranking. Include it only in the optional rating model.

---

## 4. Step-by-step plan

### Step 0: Setup (Day 1)

1. Create `task2_recsys/` with files: `data.py`, `models.py`, `train.py`, `evaluate.py`, `api.py`, `config.py`.
2. Device selection:
   ```python
   device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
   ```
3. Fix seeds (`258`) for numpy, torch and Python `random`. Report results as mean and standard deviation over 3 seeds.
4. Port your Assignment 1 PyTorch BPR into `models.py` as `class BPR(nn.Module)` and add a toy-data smoke test (random interactions, loss goes down).

### Step 1: Load data (Day 2)

1. Load train, val, test and maps. Build per-user sets of train positives (for negative sampling and for excluding seen items at ranking time).
2. Print sanity numbers and keep them for the notebook: number of users, items, train/val/test interactions, density, number of cold items, number of cold test interactions.
3. Check: every user in val/test appears in train; no cold item appears in train/val/test warm files. If not, tell Shivam.

### Step 2: Popularity floor (Day 2, about 30 minutes)

1. Count positives per item in `task2_train`. Score = count.
2. Rank excluding the user's seen items. Evaluate with the common protocol (Step 3). Log as model `popularity`.
3. For cold items, popularity has no information: report ties broken randomly (that is the honest result).

### Step 3: Evaluation code first (Day 2 to 3)

Write `evaluate.py` before training anything, so every model is judged identically. Use `shared/metrics.py` for the metric functions.

**Warm-start protocol**

1. For each user, compute scores for all warm items (users in a batch: `user_vecs @ item_mat.T` on the GPU).
2. Mask items: at validation, mask the user's train positives. At test, mask train positives **and** the user's validation item.
3. Compute the 1-based rank of the held-out item, ties broken randomly (fixed seed). Metrics: **HR@10, NDCG@10** (also HR@1, 5, 20, 50), and **pairwise accuracy** (held-out item vs 20 random unseen items per user; this is the same style of metric as in Assignment 1).
4. Report per user-activity bucket: light, medium, heavy (terciles of the user's train positive count; use `bucket_users` from `shared/metrics.py`).
5. Add bootstrap 95% confidence intervals over users (`bootstrap_ci`).

**Cold-start protocol**

1. For each row in `task2_cold_candidates.parquet`: score the true cold item and its 99 negatives for that user.
2. Metrics: HR@10, NDCG@10, pairwise accuracy (positive vs the 99 negatives). Primary protocol is the sampled one; if time permits, also rank against the full cold pool as a secondary result.
3. Baseline BPR on cold items: use the untrained initial embedding and zero bias for cold items (do not give it any extra help). Document this in the notebook.

**Model selection:** choose hyperparameters by validation NDCG@10 only. Touch the test set once at the end.

### Step 4: BPR baseline (Day 3 to 4)

Implementation details:

* Training samples: all (user, positive item) pairs in `task2_train`.
* Negatives: for each positive sample, draw an item uniformly at random and reject it if the user has it as a train positive. Also implement the popularity-based alternative: probability proportional to `count_j ** 0.75`. Compare both (this matches what you did in Assignment 1).
* Loss: `-log(sigmoid(s_ui - s_uj))` averaged over the batch, plus L2 regularization on the embeddings used in the batch.
* Optimizer: Adam. Batch size 4096 (try 2048 to 8192). Learning rate 1e-3.
* Early stopping: evaluate validation NDCG@10 every epoch (a fast sampled version while tuning: 1,000 users); stop after 5 epochs without improvement; keep the best weights.
* Search space (same trial budget for both models, for example 12 random configurations each):
  * embedding size K in {16, 32, 64}
  * regularization in {1e-5, 1e-4, 1e-3}
  * negative sampling in {uniform, popularity^0.75}
  * learning rate in {5e-4, 1e-3, 2e-3}
* Save the best model to `models/task2/bpr_seed{seed}.pt` and log metrics with `log_result(task="task2", experiment="warm", model="bpr", ...)`.

### Step 5: Content features (Day 4 to 5)

1. For each warm and cold recipe, take `core_ingredient_ids` (staples removed) and `tag ids` (tags with frequency >= 5).
2. Use `nn.EmbeddingBag(n_ingredients, K, mode="mean")` for ingredients and another for tags. Pool them, concatenate (or add), and pass through a bias-free `nn.Linear` to get `W x_i` of size K. A second small linear layer on the same pooled vector gives the scalar `w . x_i`.
3. Optional extra features (only if time allows, add as an ablation): scaled nutrition values and `minutes`, through a small MLP.
4. Store every recipe's feature index lists in padded tensors on the GPU so batches look up features by `item_idx`.

### Step 6: Feature-augmented BPR (Day 5 to 6)

1. Build `class BPRContent(BPR)` with the new term:
   ```python
   g_i = self.item(i) + self.proj(self.pool(i))          # e_i + W x_i
   b_i = self.item_bias(i) + self.content_bias(self.pool(i))
   score = b_i + (self.user(u) * g_i).sum(-1)
   ```
2. Regularize W strongly (separate weight decay for W; tune). Because W = 0 recovers the baseline, a well-tuned model should not be much worse than BPR.
3. Use identical splits, negative sampling choices and tuning budget as the baseline.
4. For cold items the learned free embedding `e_i` is untrained, so only the content term carries signal. Consider zeroing `e_i` for cold items at scoring time and say so in the notebook.
5. Optional ablation rows:
   * `bpr_content_ing_only` (ingredients only) and `bpr_content_tags_only`
   * `content_only`: user profile = mean of content vectors of liked recipes, score = cosine similarity (a TF-IDF version is fine)

### Step 7: Run the experiments (Day 6)

| Experiment name | What | Models |
| --- | --- | --- |
| `warm` | Leave-one-out by time on warm items | popularity, bpr, bpr_content (+ ablations) |
| `warm_light`, `warm_medium`, `warm_heavy` | Same, split by user activity | same |
| `cold` | Sampled 100-candidate protocol on cold items | popularity, bpr, bpr_content (+ content_only) |
| `rating` (optional) | MSE on `task2_ratings_test` | global_mean, shrunk_avg, bias_only, mf_bias, gbm_stack |

Each final number is the mean over 3 seeds with a bootstrap CI. Log with `log_result` (see `complete_guide.md`, section "Results contract").

### Step 8: Demo API (Day 6, required by Aditya)

Implement in `task2_recsys/api.py`:

```python
def recommend_similar(liked_recipe_ids: list[int], top_k: int = 10,
                      exclude_ids: list[int] | None = None,
                      diet: list[str] | None = None) -> list[dict]:
    """Each dict: {"recipe_id": int, "name": str, "score": float,
                   "shared_ingredients": list[str], "shared_tags": list[str]}"""
```

How it works for a user who is not in the trained model (fold-in):

1. Map liked `recipe_id` to `item_idx`. Compute the user vector as the mean of the liked recipes' final vectors `g_i` (use `e_i + W x_i`).
2. Score all items `g_i . user_vec + b_i`. Exclude liked items and `exclude_ids`.
3. If `diet` is given, drop recipes failing `shared.diet.passes_diet(recipe_id, diet)` (Shivam's stretch; if absent, ignore).
4. Explanation: `shared_ingredients` = the ingredients and tags a recommended recipe has in common with the liked set, ordered by inverse frequency (rarer shared items first). Return the top 3 to 5.
5. Single liked recipe: the same code works (the mean is the recipe's own vector).
6. Load models and tables once at import time (Aditya's app caches the module).

Save the final model, the item vector matrix and a small `recipe_names.json` to `models/task2/` so the app does not need to retrain.

---

## 5. What the end of the task must look like

**Files**

* `task2_recsys/` code that runs end to end from the processed data.
* `models/task2/` containing saved model for each seed and the best seed's item vectors.
* `results/results.jsonl` containing every number below for all models.
* `notebooks/aditi_task2.ipynb`: clean, documented, readable as exported HTML (graders do not run code).

**Tables and plots the notebook must contain**

1. Dataset summary after filtering (users, items, interactions, density, cold-item count).
2. Main results table: rows = popularity, BPR, BPR+content; columns = HR@10, NDCG@10, pairwise accuracy, for warm and for cold, with 95% CIs.
3. Bucket results (light, medium, heavy) as a grouped bar chart.
4. HR@k curve for k = 1 to 50 for the three models.
5. Training curves (loss and validation NDCG@10 per epoch) for both models.
6. Hyperparameter search table (config and validation score).
7. Ablation table (ingredients only, tags only, content only).
8. Three to five worked examples: a user's liked recipes, top recommendations from baseline and actual model, with the shared ingredients; include at least one case where the actual model fails.

**Written discussion for the notebook** (Context, Discussion, Code for Modeling and Evaluation, as the rubric asks)

* Why the task is a ranking problem on implicit feedback and why positives are rating >= 4.
* Why BPR is the closest baseline and why popularity is the floor.
* What the content term adds, and what it costs (more parameters, tuning, feature quality).
* Sparsity handling: 5-core filter, regularization, buckets.
* Honest limits: one site, rating skew, no recipe quantities, cold-start protocol is sampled.

**Definition of done**

- [ ] Both models trained with 3 seeds, tuned with the same budget on validation only.
- [ ] Every number logged to `results/results.jsonl` with CIs.
- [ ] `recommend_similar` returns the documented dictionary format and runs in under 2 seconds for a typical request.
- [ ] Notebook section complete and runs top to bottom.
- [ ] You can explain every cell in the video.

---

## 6. How your work joins the others

| Teammate | What they take from you | What you take from them |
| --- | --- | --- |
| Shivam | Reports of any data problems (leakage, missing users) | Processed data, splits, id maps, ingredient and tag vocabularies, diet filter (stretch) |
| Shoumik | Nothing in the core. After the gate you help with text-generation training | The pair data is separate; you share only `recipes.parquet` |
| Aditya | `recommend_similar`, model files, `results.jsonl` rows, notebook section, your 3.5 minutes of video | Metric functions, results logger, plotting style, the app that calls your API |

Hand-off deadlines (details in `complete_guide.md`): data from Shivam by end of Day 2; baseline numbers logged by Day 4; `recommend_similar` working by Day 6; notebook section final by Day 8.

---

## 7. Time plan

| Day | Work |
| --- | --- |
| 1 | Setup, port BPR, toy test, read Assignment 1 code |
| 2 | Load data, popularity, evaluation code |
| 3 to 4 | BPR baseline tuned and logged (checkpoint: baseline numbers on Day 4) |
| 5 to 6 | Content features, feature-augmented BPR, experiments, API |
| 7 | Gate: baseline and actual evaluated and logged; notebook draft merged |
| 7 to 8 | Ablations, CIs, plots, discussion; optional rating task; help with text generation if the gate is met |
| 9 to 10 | Rehearse and record your part of the video; fix anything the merge found |

---

## 8. Video part (about 3.5 minutes)

* Modeling, Task 2 (about 2 minutes): formulation, baseline vs actual with the two formulas, what the content term does (resume analogy), one slide on architecture, a short walk through the key cells.
* Evaluation, Task 2 (about 1.5 minutes): protocol (leave-one-out by time, sampled cold protocol), main results table, the cold-start result, one failure example.

---

## 9. Pitfalls checklist

* Splitting randomly instead of by time (leakage).
* Recommending recipes the user already cooked (always mask train positives, plus the val item at test time).
* Giving the actual model more tuning budget than the baseline.
* Tuning on test.
* Comparing sampled-candidate metrics with full-ranking metrics. Say which protocol each number uses.
* Reporting a single seed.
* Forgetting to mask cold items from the warm candidate pool.
* Leaving big outputs (long printed tables) in the notebook; the HTML export should stay readable.

## 10. Questions to ask others

* Shivam: anything unexpected in the splits or id maps.
* Aditya: metric function signatures or results format.
* If the actual model loses on warm items, do not hide it. Report it, show the cold result, and explain why.

---

## 11. Where this actually got to (as of 2026-11-26)

Full experiment-by-experiment log, including everything that failed: **`outcome_analysis.md`** at the repo root. That file is the source of truth for every number; this section is just the state and the commands.

### What is done

| Item | State |
| --- | --- |
| `task2_recsys/` (data, models, train, evaluate, tune, hybrid, w2v, api, artifacts, make_figures, run_experiments) | done, 121 tests pass (`pytest task2_recsys/tests shared/tests`) |
| `models/task2/` | `bpr_seed{1,2,3}.pt`, `bpr_content_seed{1,2,3}.pt`, API artifacts, `ingredient_w2v.model` |
| `results/results.jsonl` | every reported number, 3 seeds, bootstrap CIs |
| `recommend_similar` | documented keys, ~50 ms (budget 2 s), near-match explanations |
| `notebooks/aditi_task2.ipynb` | 43 cells written, all 8 required tables/plots + discussion |

### Headline results (test set, 3 seeds)

* **Cold start is the win.** `bpr_content` HR@10 0.183 vs `bpr` 0.099 vs popularity 0.103 (both baselines are at chance). Paired CI on the difference excludes 0 comfortably.
* **Warm is a negative result.** `bpr_content` ties `bpr` on HR@10/NDCG@10, and **popularity is not beaten** by either. Reported as such, per the pitfalls list above.
* The best model overall is a blend of log-popularity with content similarity; at the accuracy-optimal weight it beats popularity on warm (HR@10 0.0266 vs 0.0239) *and* wins cold.
* **The recurring finding:** every change that raised warm accuracy moved the model closer to just recommending popular recipes (BPR fills 96% of its slots with the 50 most-liked recipes); every change that made recommendations personal lowered warm accuracy. The app deliberately takes the personal end of that trade.

### Commands, in order

```bash
# data (once)
python -m data_pipeline.build_processed
python -m data_pipeline.make_splits

# tuning + final models (writes results/results.jsonl and models/task2/)
python -m task2_recsys.run_experiments search-content
python -m task2_recsys.run_experiments final
python -m task2_recsys.run_experiments ablations
python -m task2_recsys.run_experiments paired
python -m task2_recsys.run_experiments hybrids
python -m task2_recsys.run_experiments hybrid-logpop
python -m task2_recsys.run_experiments profile-sweep
python -m task2_recsys.run_experiments app-alpha

# app artifacts + notebook data
python -m task2_recsys.w2v
python -m task2_recsys.artifacts
python -m task2_recsys.make_figures        # ~25 min

# execute the notebook (REQUIRED - it currently has no outputs)
cd notebooks && python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1200 aditi_task2.ipynb
```

Run everything from the repo root with `cse258project/bin/python`, and prefix long jobs with `caffeinate -dims` or the laptop sleeps mid-run (two early timing numbers were ruined that way).

### Open items

1. **Execute the notebook.** It has no outputs right now; the last command above fixes that. Not yet verified on the current version of the cells.
2. **Tell Aditya** to add these to `shared/results.py` (they log with a warning today, and only he and Shivam edit `shared/`): models `bpr_content_sqrtn`, `item_knn`, `hybrid_pop_content`, `hybrid_bpr_content`, `hybrid_logpop_content`, `hybrid_profile`, `hybrid_final`; experiment `cold_b`.
3. **Tell Shivam** that there is no cold validation split, so the 20,000 cold queries were halved - half A to choose the blend weight, half B to report. The halves share items, so they are not fully independent.
4. **Nothing is committed to git.** `requirements.txt` is modified (added `kaggle`, `huggingface_hub`); `task2_recsys/`, `notebooks/`, `outcome_analysis.md` and `results/*.json` are untracked. `cse258project/` (the venv) and `.DS_Store` are untracked too and should be added to `.gitignore` before any `git add .`.
5. **`results/task2_figures.json` is stale** in one respect: it lacks the `final_warm_users` key that `make_figures.py` now writes. The notebook falls back to `tune.VAL_USERS`, so nothing is wrong, but re-running `make_figures` would tidy it.
6. **Optional, not started:** the rating-prediction task (section 7's `rating` experiment), the full cold-pool ranking as a secondary protocol, and nutrition/`minutes` as *model* features (they were tested as similarity features and did not help).
7. **Video.** Nothing recorded. The two genre failures (Indian curry drifting to generic chicken dishes; `greek seasoning` showing up among taco seasonings) are the honest failure example for the evaluation half.
