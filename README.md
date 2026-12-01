# kitchen_buddy_recipe_recommender

Kitchen Buddy: a recipe recommender for CSE 258 Assignment 2. Three components:

| Component | What the user does | Owner |
| --- | --- | --- |
| Spin up a recipe | Enters ingredients they have; gets the closest recipes | Shivam |
| Cooked before, try this | Picks recipes they liked; gets similar recipes | Aditi |
| Swaps and healthy variants | Sets nutrition targets; sees ingredient swaps | Shoumik |

Aditya: shared evaluation code, app, related work, merged notebook, video, submission.

Full plan and shared contracts: `docs/complete_guide.md`. Each person's to-do list: `docs/<Name>.md`.

## Setup

Run the command below from the repo root.

#### 1. Environment

```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### 2. Data

```
export KAGGLE_USERNAME=<user> KAGGLE_KEY=<key>    # or put them in ~/.kaggle/kaggle.json
python -m data_pipeline.download                  # -> data/raw/              (1.1 GB)
python -m data_pipeline.build_processed           # -> data/processed/        (526 MB)
python -m data_pipeline.make_splits
```

**Manual download (if the script fails or you have no Kaggle key).** Put the four files here by hand, then run the last two commands above (`build_processed`, `make_splits`):

| File(s) | Source | Put in |
| --- | --- | --- |
| `RAW_recipes.csv`, `RAW_interactions.csv` | Kaggle: https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions (download, unzip, keep these two) | `data/raw/foodcom/` |
| `pairs.parquet`, `recipes.parquet` | Hugging Face (no login): https://huggingface.co/datasets/lishuyang/recipepairs, Files tab | `data/raw/recipepairs/` |

`python -m data_pipeline.download --only pairs` needs no credentials, so only Food.com needs a Kaggle account. The team Google Drive also holds a copy of `data/` and `models/`.

#### 3. Trained models

```
python -m task1_retrieval.embeddings
```

That takes about 50 minutes, and `python -m task1_retrieval.evaluate` about 40 more. Task 1 is the slow part: a full rebuild from raw data takes roughly 2 hours 15 minutes in all. It trains the ingredient Word2Vec, tunes tau, gamma and lambda on the validation queries, and saves the similarity matrix and the chosen settings into `models/task1/similarity.npz` and `config.json`.

#### 4. Task 2 (cooked before, try this)

After the data step above. Prefix long jobs with `caffeinate -dims` on a Mac, or the laptop can sleep mid-run. Saves models to `models/task2/`, logs numbers to `results/results.jsonl`, and writes the plot data the notebook reads.

```
python -m task2_recsys.run_experiments search-bpr        # 12-config BPR search
python -m task2_recsys.run_experiments search-content    # same grid + content penalty
python -m task2_recsys.run_experiments final             # 3 seeds each; test set; ~20 min
python -m task2_recsys.run_experiments ablations
python -m task2_recsys.run_experiments paired            # -> results/task2_paired.json
python -m task2_recsys.run_experiments hybrids
python -m task2_recsys.run_experiments hybrid-logpop
python -m task2_recsys.run_experiments profile-sweep
python -m task2_recsys.w2v                               # ingredient Word2Vec for the app
python -m task2_recsys.run_experiments app-alpha
python -m task2_recsys.run_experiments shipped           # app's alpha 2.0 model on full test; ~40 min
python -m task2_recsys.artifacts
python -m task2_recsys.make_figures                      # ~25 min; -> results/task2_figures.json
```

Then execute the notebook (it only loads saved results; no training):

```
cd notebooks && python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1200 aditi_task2.ipynb
```

`recommend_similar` is what the app calls. Tests: `pytest task2_recsys/tests shared/tests`.

#### 5. Task 3 (swaps and nutrition)

```
bash task3_swaps/run_all.sh        # about 12 minutes on a GPU, after the data step above; rebuilds models/task3, results/task3_tables and the notebook
```

The hand labels that set the alignment threshold (89, on normalized ingredient names) are in `task3_swaps/labels/`; `pairs.py` copies them into `data/interim_task3/` on the first run. Nothing else to configure.

## Layout

```
data/raw/            untouched downloads (never edit; not in git)
data/processed/      processed data and splits (Shivam; read-only for others; not in git)
shared/              shared code: text, io, diet (Shivam); metrics, results, plotting (Aditya)
shared/tests/        unit tests (run with: pytest shared/tests)
data_pipeline/       cleaning and split scripts (Shivam)
task1_retrieval/     pantry retrieval and api.py (Shivam)
task2_recsys/        BPR, content model and api.py (Aditi)
task3_swaps/         swaps, nutrition models and api.py (Shoumik)
app/                 Streamlit app (Aditya)
models/              saved model files, one folder per task (not in git)
results/             results.jsonl: every reported number, logged once
notebooks/           one notebook per person, then the merged workbook.ipynb
docs/                project plan and notes
```

## Rules

- Edit only your own folders. Only Aditya and Shivam edit `shared/`.
- Ask before changing a shared file or a function signature, and tell everyone when you do.
- Log every number you report with `shared/results.py` so the notebook and video match.
- Seed 258 for data and sampling; nobody re-splits the data.

## Shared evaluation code: how to use it

Always use these functions for evaluation, logging and plots, so every task measures and reports things the same way. Run the tests with `pytest shared/tests`.

### Ranking metrics (`shared/metrics.py`)

Score every candidate for each user, find where the true item lands, then compute metrics from those ranks:

```python
from shared.metrics import ranks_of_targets, hit_rate_at_k, ndcg_at_k, mrr, per_query_ndcg, bootstrap_ci

# scores: (n_users, n_candidates) model scores; target_idx: column of each user's true item
# exclude_mask (optional): True for candidates to ignore, e.g. the user's training items
ranks = ranks_of_targets(scores, target_idx, exclude_mask=train_mask)

hr10   = hit_rate_at_k(ranks, 10)          # share of users whose true item is in the top 10
ndcg10 = ndcg_at_k(ranks, 10)              # like HR@10, but higher ranks count more
mrr_   = mrr(ranks)                        # mean of 1 / rank

# 95% confidence intervals: pass one value per user
hr_ci   = bootstrap_ci(ranks <= 10)
ndcg_ci = bootstrap_ci(per_query_ndcg(ranks, 10))
```

For a single query, `rank_of_target(scores, target_idx, exclude_idx=...)` returns one rank. Ties are broken randomly (seed 258 by default), so a model that scores everything the same gets an average rank, not rank 1. `recall_at_k` is the same as `hit_rate_at_k` (one held-out item per query).

### Other metrics

```python
from shared.metrics import pairwise_accuracy, set_precision_recall_at_k, mse, r2, bucket_users

pairwise_accuracy(pos_scores, neg_scores)         # P(true item beats a negative); ties count 0.5
                                                  # neg_scores can be (n,) or (n, n_negatives)
precision, recall = set_precision_recall_at_k(ranked_lists, true_sets, k=5)   # several correct answers
mse(y_true, y_pred); r2(y_true, y_pred)           # regression (ratings, nutrition)
buckets = bucket_users(train_counts)              # "light" / "medium" / "heavy" per user
```

### Is the model really better than the baseline?

Compare two models on the **same** users with a paired bootstrap. If the interval does not contain 0, the difference is unlikely to be luck:

```python
from shared.metrics import paired_bootstrap_ci
lo, hi = paired_bootstrap_ci(per_query_ndcg(ranks_model, 10), per_query_ndcg(ranks_baseline, 10))
```

### Logging results (`shared/results.py`)

Log every number you will report, **once**, with the standard names from `docs/complete_guide.md` (section 6). A misspelled name prints a warning.

```python
from shared.results import log_result, results_table

log_result("task2", "warm", "bpr", "hr@10", hr10, ci=hr_ci, n=len(ranks), seed=1)
log_result("task2", "warm", "bpr", "ndcg@10", ndcg10, ci=ndcg_ci, n=len(ranks), seed=1)
```

- Log each training seed separately (`seed=1`, `2`, `3`); tables average over seeds.
- Re-running is fine: the newest entry for the same task, experiment, model, metric and seed is used.
- Leave `seed` out for models that are not trained (e.g. popularity, Jaccard).

Read the numbers back for the notebook:

```python
results_table("task2", "warm", ["hr@10", "ndcg@10"], models=["popularity", "bpr", "bpr_content"])
results_table("task2", "warm", ["hr@10"], with_ci=True)     # cells like "0.3200 [0.3100, 0.3300]"
```

### Plots (`shared/plotting.py`)

Every model has a fixed color across the whole notebook: baselines in gray, the actual models in blue.

```python
from shared import plotting
plotting.set_style()                                  # once, at the top of each notebook

# bars straight from results.jsonl, error bars from the logged confidence intervals
plotting.bar_with_ci("task2", "warm", ["hr@10", "ndcg@10"], models=["popularity", "bpr", "bpr_content"])

# lines, e.g. hit rate as k grows (bands = optional shaded intervals)
plotting.line_chart([1, 5, 10, 20], {"bpr": hr_bpr, "bpr_content": hr_content},
                    title="HR@k", xlabel="k", ylabel="hit rate")
```

Every plot needs a title and axis labels.

## Running the app

```
streamlit run app/app.py
```
