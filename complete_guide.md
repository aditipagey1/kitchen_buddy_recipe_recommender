# Kitchen Buddy: complete guide

Team project for CSE 258 Assignment 2. This is the main file. It explains how the five files fit together and holds the **shared contracts** (data files, function signatures, experiment names, schedule) that make the four people's work join up.

If you need an idea or a detail:

1. Look in this file for the shared rule or contract.
2. Look in your own file (`Aditi.md`, `Shoumik.md`, `Shivam.md`, `Aditya.md`) for your steps.
3. Look in a teammate's file to see what they deliver to you.

---

## 1. The project in one page

Kitchen Buddy helps people skip the "what do I cook?" decision. It has three components:

| Component | What the user does | Owner |
| --- | --- | --- |
| Spin up a recipe | Enters ingredients they have; gets the closest recipes | Shivam |
| Cooked before, try this (separate tab) | Picks recipes they cooked and liked; gets similar recipes | Aditi |
| Swaps and healthy variants | Sets nutrition targets and limits; sees ingredient swaps next to each recipe | Shoumik |

Aditya builds the shared evaluation code, the app that ties the three together, the related-work section, the merged notebook, the video and the submission.

Each component has **one baseline** (the closest simple model) and **one actual model** (the advanced one). The comparison is the evaluation story.

| Component | Baseline | Actual model | Why the actual model should be better |
| --- | --- | --- | --- |
| Task 1: Spin up | Jaccard overlap (exact match) | Soft ingredient matching with embeddings, idf weighting, blended coverage and usage | Near-matches count (cheddar for parmesan); rare ingredients matter more than onion |
| Task 2: Cooked before | BPR (interactions only) | Feature-augmented BPR (adds ingredient and tag content) | Recipes with few or no ratings still get a sensible vector; helps light users and cold recipes |
| Task 3: Swaps | Co-occurrence / PMI swap table | Context-aware swap scorer plus nutrition-effect model, ranked by plausibility x gain | The swap depends on the recipe (butter in a cake vs a sauté) and on the user's targets |

An advanced model is **not guaranteed** to win. The rubric asks that results make sense and that negative results are explained. Report what happens.

Stretch goals (only after the Day 7 gate): dietary restriction filters (Shivam) and recipe text generation (Shoumik, with help from Aditi).

---

## 2. Team and file index

| Person | Letter | Load | File | Owns | Delivers to others |
| --- | --- | --- | --- | --- | --- |
| Aditi | A | Heavy | `Aditi.md` | Task 2 recommender (BPR baseline, feature-augmented BPR, evaluation, fold-in API) | `recommend_similar`, model files, Task 2 results rows, notebook section |
| Shoumik | B | Heavy | `Shoumik.md` | Task 3 swaps (PMI baseline, context scorer, nutrition models, health gain; stretch text generation) | `suggest_swaps`, `predict_nutrition`, optional `rewrite_steps`, Task 3 results rows, notebook section |
| Shivam | C | Medium | `Shivam.md` | Data pipeline and all splits, exploratory analysis, Task 1 retrieval (Jaccard baseline, soft matching); stretch diet filters | All processed data and splits (**end of Day 2**), `normalize_ingredient`, `recommend_from_pantry`, Task 1 results rows, notebook section |
| Aditya | D | Medium | `Aditya.md` | Shared metrics and logger (**end of Day 2**), related work, app, notebook merge, slides, video, submission | `shared/metrics.py`, `shared/results.py`, `shared/plotting.py`, the app, final files |
| Everyone | | | `complete_guide.md` | Shared contracts | |

Who needs what from whom:

| Needs | Aditi | Shoumik | Shivam | Aditya |
| --- | --- | --- | --- | --- |
| Processed data and splits | from Shivam | from Shivam | produces | from Shivam |
| Ingredient normalization | from Shivam | from Shivam | produces | from Shivam |
| Metric functions, logger, plotting | from Aditya | from Aditya | from Aditya | produces |
| Word2Vec ingredient model | no | from Shivam (or trains own) | produces | no |
| Diet filter (stretch) | from Shivam (optional) | from Shivam (optional) | produces | from Shivam (optional) |
| Model APIs for the app | produces | produces | produces | consumes |

---

## 3. Repo layout

```
kitchen_buddy/
├── data/
│   ├── raw/                          # untouched downloads (never edit)
│   │   ├── foodcom/                  # Kaggle files (check actual names)
│   │   └── recipepairs/              # Hugging Face files
│   └── processed/                    # produced by Shivam; read-only for everyone else
│       ├── recipes.parquet
│       ├── interactions_all.parquet
│       ├── pairs.parquet
│       ├── ingredient_vocab.json
│       ├── tag_vocab.json
│       ├── staples.json
│       ├── task3_pair_diffs.parquet  # Shoumik
│       ├── task3_swaps.parquet       # Shoumik
│       └── splits/
│           ├── task1_recipe_split.parquet
│           ├── task2_train.parquet, task2_val.parquet, task2_test.parquet
│           ├── task2_cold_items.json, task2_cold_test.parquet, task2_cold_candidates.parquet
│           ├── task2_id_maps.json
│           ├── task2_ratings_train.parquet, task2_ratings_val.parquet, task2_ratings_test.parquet
│           └── task3_pair_split.parquet
├── shared/
│   ├── text.py        # normalize_ingredient            (Shivam)
│   ├── io.py          # load_* helpers                  (Shivam)
│   ├── diet.py        # stretch                         (Shivam)
│   ├── metrics.py     # ranking and regression metrics  (Aditya)
│   ├── results.py     # log_result, load_results        (Aditya)
│   └── plotting.py    # shared plot style               (Aditya)
├── data_pipeline/     # make_splits.py and cleaning     (Shivam)
├── task1_retrieval/   # Jaccard, blends, queries, api   (Shivam)
├── task2_recsys/      # BPR, content model, api         (Aditi)
├── task3_swaps/       # swaps, nutrition, api, textgen  (Shoumik)
├── app/               # Streamlit app, stubs            (Aditya)
├── models/            # saved artifacts: task1/, task2/, task3/
├── results/results.jsonl
├── notebooks/         # one notebook per person, then workbook.ipynb (merged by Aditya)
└── docs/              # these five md files, data_notes.md, split_summary.md
```

Rule: each person edits only their own folders. Only Aditya and Shivam touch `shared/`. Ask before changing anything in someone else's folder.

---

## 4. Data contract

Full details are in `Shivam.md`. Summary of the files everyone relies on:

| File | Key columns |
| --- | --- |
| `recipes.parquet` | `recipe_id, item_idx (nullable), name, minutes, n_steps, n_ingredients, tags, ingredients, ingredient_ids, core_ingredient_ids, steps, description, calories, total_fat_pdv, sugar_pdv, sodium_pdv, protein_pdv, sat_fat_pdv, carbs_pdv, source` (+ diet flags in the stretch) |
| `interactions_all.parquet` | `user_id, recipe_id, rating, date, review` |
| `pairs.parquet` | `pair_id, base_recipe_id, target_recipe_id` + descriptive columns from Recipe Pairs |
| `splits/task2_*.parquet` | `user_idx, item_idx, user_id, recipe_id, rating, date` |
| `splits/task2_cold_candidates.parquet` | `user_idx, pos_item_idx, neg_item_idx (list of 99)` |
| `splits/task2_id_maps.json` | `user_id_to_idx, recipe_id_to_idx, n_users, n_items, cold_item_idx` |
| `splits/task1_recipe_split.parquet` | `recipe_id, split` |
| `splits/task3_pair_split.parquet` | `pair_id, split` (split by base recipe) |
| `ingredient_vocab.json`, `tag_vocab.json` | `ingredient_to_id` (or `tag_to_id`), `id_to_ingredient` (or `id_to_tag`), `freq` |

Nutrient names (order verified by Shivam in `docs/data_notes.md`): `calories, total_fat_pdv, sugar_pdv, sodium_pdv, protein_pdv, sat_fat_pdv, carbs_pdv`.

Split rules (seed 258 everywhere):

* Task 1: recipes split 80/10/10; evaluation pool = all recipes.
* Task 2: positives are rating >= 4; 5-core; 10% of items held out as cold items; warm interactions split by time per user (last = test, second to last = val).
* Task 3: pairs split 80/10/10 by base recipe.

Nobody re-splits data. If a split looks wrong, tell Shivam.

---

## 5. Code contract (function signatures)

These are what the app calls. Keep them stable.

```python
# shared/text.py (Shivam)
def normalize_ingredient(raw: str) -> str

# task1_retrieval/api.py (Shivam)
def recommend_from_pantry(pantry: list[str], top_k: int = 10,
                          diet: list[str] | None = None) -> list[dict]
# -> {"recipe_id", "name", "score", "coverage", "matched": list[str], "missing": list[str]}

# task2_recsys/api.py (Aditi)
def recommend_similar(liked_recipe_ids: list[int], top_k: int = 10,
                      exclude_ids: list[int] | None = None,
                      diet: list[str] | None = None) -> list[dict]
# -> {"recipe_id", "name", "score", "shared_ingredients": list[str], "shared_tags": list[str]}

# task3_swaps/api.py (Shoumik)
def suggest_swaps(recipe_id: int, targets: dict | None = None, top_k: int = 5,
                  diet: list[str] | None = None) -> list[dict]
# -> {"ingredient_from", "ingredient_to", "plausibility", "effect": {nutrient: delta}, "gain", "score"}
def predict_nutrition(ingredients: list[str]) -> dict

# task3_swaps/textgen.py (Shoumik, stretch)
def rewrite_steps(recipe_id: int, swap: dict) -> list[str]

# shared/diet.py (Shivam, stretch)
DIETS = ["vegan", "vegetarian", "gluten_free", "dairy_free", "nut_free"]
def passes_diet(recipe_id: int, diet: list[str]) -> bool
def ingredient_ok(ingredient: str, diet: list[str]) -> bool

# shared/metrics.py (Aditya)
rank_of_target, hit_rate_at_k, ndcg_at_k, mrr, pairwise_accuracy, mse, r2,
set_precision_recall_at_k, bootstrap_ci, bucket_users   (recall_at_k = hit_rate_at_k)

# shared/results.py (Aditya)
def log_result(task, experiment, model, metric, value, ci=None, n=None, seed=None, extra=None)
```

Targets format (app to `suggest_swaps`):

```python
targets = {
  "calories":    {"direction": "lower",  "weight": 1.0, "limit": 500},
  "sugar_pdv":   {"direction": "lower",  "weight": 0.5, "limit": None},
  "protein_pdv": {"direction": "higher", "weight": 0.5, "limit": None},
}
```

Return types are lists of plain dictionaries with exactly the keys above. A function with no result returns an empty list, never raises.

---

## 6. Results contract

Every number that appears in the notebook or video is logged once with `log_result` and read back from `results/results.jsonl` by Aditya's summary tables. This avoids typos and mismatches between video and code.

One JSON line per number: `{"task", "experiment", "model", "metric", "value", "ci": [lo, hi], "n", "seed", "extra"}`.

Standard names (use exactly these):

| Task | Experiment names | Model names | Metric names |
| --- | --- | --- | --- |
| `task1` | `masked_0.3`, `masked_0.5`, `masked_0.5_noise5`, `substitute_variant` | `jaccard`, `exact_blend`, `soft_blend` | `recall@1`, `recall@5`, `recall@10`, `recall@50`, `mrr` |
| `task2` | `warm`, `warm_light`, `warm_medium`, `warm_heavy`, `cold`, `rating` | `popularity`, `bpr`, `bpr_content`, ablations (`bpr_content_ing_only`, `bpr_content_tags_only`, `content_only`), rating models (`global_mean`, `shrunk_avg`, `bias_only`, `mf_bias`, `gbm_stack`) | `hr@10`, `ndcg@10`, `pairwise_acc`, `hr@k` for other k, `mse` |
| `task3` | `swap_pred`, `nutrition_reg`, `effect_validation`, `health_gain`, `textgen` | `freq_swap`, `pmi`, `ctx_scorer`, `mean_nutrition`, `ridge`, `gbm`/`mlp`, text models (`word_replace`, `seq2seq`) | `hr@1`, `hr@5`, `hr@10`, `mrr`, `precision@k`, `recall@k`, `mse`, `r2`, `sign_agreement`, `corr`, `mean_gain`, `rouge`, `bleu` |

Every result: mean over 3 seeds where a model trains (Tasks 2 and 3), fixed seed 258 for data and query sampling, 95% bootstrap CI over users or queries.

---

## 7. Dependency map and schedule

Day 1 is the first working day. The assignment is tentatively due Tuesday of week 10; confirm the exact deadline on Gradescope and count back from it. Stretch work starts only after the Day 7 gate.

| Day | Aditi | Shoumik | Shivam | Aditya | Hand-off |
| --- | --- | --- | --- | --- | --- |
| 1 | Setup, port BPR, toy test | Inspect Recipe Pairs | Download, load, normalization with tests | Repo skeleton, environment, start metrics | Team agrees this guide |
| 2 | Load data, popularity, eval code | Pair diffs | Nutrition parsing, vocab, recipe table, **all splits** | **Metrics v1, logger, plotting** | **Shivam's data and Aditya's metrics ready** |
| 3 | BPR baseline | Alignment, `freq_swap`, `pmi` | Exploratory analysis, query sets, Jaccard | App skeleton with stubs, reading | |
| 4 | BPR tuned and logged | Embeddings, baselines logged | Exact blend, EDA done | Check baseline rows in results | **Baseline checkpoint: all three baselines logged** |
| 5 | Content features | Context scorer | Word2Vec, soft blend | Related work table, integrate APIs as they arrive | |
| 6 | Feature-augmented BPR, experiments, API | Nutrition models, gain, API | Tuning, evaluation, API | Integration check, demo script | **All three APIs ready** |
| 7 | Logging, draft section | Logging, draft section | Logging, draft section | **Gate meeting** | **Gate: baseline and actual evaluated and logged for every task** |
| 7 to 8 | Ablations, plots, discussion | Ablations, plots, discussion; stretch if gate met | Breakdowns, discussion; stretch if gate met | Merge notebook, slides, related work paragraphs | **Notebook sections final by Day 8** |
| 9 | Rehearse, record | Rehearse, record (optional seq2seq run) | Rehearse, record | Export HTML, rehearsal, record | |
| 10 | Fix issues | Fix issues | Fix issues | mp4, upload, links, **submit**, peer grading starts | **Submission before the Gradescope deadline** |

**Gate (Day 7):** for each of the three tasks: baseline evaluated, actual model evaluated on the same data, numbers logged with CIs, notebook section drafted. If all three pass, the stretch goals go ahead. If not, they are cut and the time goes to evaluation depth.

---

## 8. Notebook structure and merging

Each person writes a self-contained notebook, then Aditya merges them into `workbook.ipynb` and exports `workbook.html`. Graders do not run the code; they watch the video while following the HTML. So it must be clean, documented, and readable as is.

Final order:

1. Predictive task (Aditya)
2. Exploratory analysis and preprocessing (Shivam)
3. Modeling: Task 1 (Shivam), Task 2 (Aditi), Task 3 (Shoumik)
4. Evaluation: Task 1, Task 2, Task 3, then shared methodology and cross-task summary (Aditya)
5. Related work (Aditya)
6. Demo and stretch results

Each of sections 2, 3 and 4 should have three parts, the way the rubric words them: **Context**, **Discussion**, **Code**.

Notebook style rules:

* A short markdown cell above each code block explaining what it does and why.
* No debug printouts; use `.head()` for tables.
* Titles and axis labels on every plot; the same color per model across the notebook.
* Seeds visible. Every number in the notebook comes from `results.jsonl` or a cell that prints it.
* Heavy training cells are shown but may load saved results; say so in a markdown cell.

---

## 9. Video plan (about 20 minutes)

| Order | Graded section | Minutes | Presenter | Source files |
| --- | --- | --- | --- | --- |
| 1 | Predictive task | 3 | Aditya (with all) | `Aditya.md` |
| 2 | Exploratory analysis and preprocessing | 3 | Shivam | `Shivam.md` |
| 3 | Modeling | 5 (Task 2: 2, Task 3: 2, Task 1: 1) | Aditi, Shoumik, Shivam | each person's file |
| 4 | Evaluation | 5 (Task 2: 1.5, Task 3: 1.5, Task 1: 1, shared methodology: 1) | Aditi, Shoumik, Shivam, Aditya | each person's file |
| 5 | Related work | 2 | Aditya | `Aditya.md` |
| 6 | Demo and stretch goals | 2 | Aditya, with Shoumik for text generation | `Aditya.md`, `Shoumik.md` |

Rules: label each section clearly; stay within about 10% of 20 minutes (graders may watch at faster speed or skip the end); show the notebook cells while explaining code; everyone speaks in their own words about their own work; rehearse once with a timer.

---

## 10. Rubric mapping

The assignment is worth 29 marks: 5 per section for 5 sections, plus 4 for peer grading.

| Section | Who supplies it | What a 4 needs | What can reach a 5 |
| --- | --- | --- | --- |
| 1. Predictive task | Aditya | Tasks stated precisely; evaluation, baselines and validity checks explained | A clear link between the three tasks and the product, with limits discussed |
| 2. Exploratory analysis, preprocessing | Shivam | Data origin and purpose, processing choices, tables and plots | Verified nutrition order, funnel of filters, insightful long-tail and sparsity analysis |
| 3. Modeling | Aditi, Shoumik, Shivam | Formulation (inputs, outputs, objective), tradeoffs between models, code walkthrough | The feature-augmented model, context-aware swaps with nutrition effects |
| 4. Evaluation | Aditi, Shoumik, Shivam, Aditya | Metrics justified, baselines compared, results make sense or negative results explained | Cold-start protocol, effect validation on clean pairs, CIs, ablations |
| 5. Related work | Aditya | Prior dataset use, prior approaches, comparison with ours | Honest comparison with different protocols noted |

A 1 is given when the video does not match the code or "seems automatically generated". A 2 when comparisons are missing.

---

## 11. Decisions and assumptions (confirm or change)

| Decision | Current choice |
| --- | --- |
| Positives for Task 2 | Rating >= 4 |
| Cold-start protocol | 10% of items held out; 99 sampled negatives per cold test interaction |
| Baselines | One closest baseline per component (plus popularity as a free floor in Task 2) |
| Swap effect | Both empirical and regression methods, validated against clean single-swap pairs |
| "Healthy" definition | User picks nutrients, direction, weight and optional limit |
| Seeds | 258 for data; 3 seeds for model training |
| Compute | Laptop GPU (CUDA or MPS) for PyTorch parts; CPU is fine for the rest |
| Stretch goals | Diet filters and text generation, only after the Day 7 gate |
| Peer grading | Assumed every team member does it; confirm |

---

## 12. Definition of done (project level)

- [ ] All data files and splits exist and pass the leakage checks.
- [ ] Each of the three tasks has a baseline and an actual model, evaluated on the same data with CIs, logged to `results/results.jsonl`.
- [ ] Three APIs match the documented signatures and respond in under 2 seconds.
- [ ] The app runs with both tabs, health targets and (if done) diet selector.
- [ ] `workbook.html` starts with `<!DOCTYPE html>`, reads cleanly, and its numbers match the video.
- [ ] The video is an mp4 larger than 1 MB, about 20 minutes, link in `video_url.txt` as a single line.
- [ ] Both files uploaded to Gradescope on time (no late submissions).
- [ ] Peer grading done.

---

## 13. Common failure points

* Data and splits late: everyone is blocked. Shivam's Day 2 deadline is the most important date.
* Different people using different protocols for the same metric. Everyone uses `shared/metrics.py`.
* The actual model given more tuning than the baseline. Give both the same budget.
* Random splits or test-set tuning.
* Claiming nutrition effects as measured. They are estimates.
* Video that does not match the notebook, or recorded before numbers were final.
* Scope creep: stretch goals before the gate.
* Unusual video codec, wrong Drive permission, or an HTML file that is a renamed notebook.

---

## 14. Quick index: if you need X, look at Y

| You need | Look at |
| --- | --- |
| The overall plan or what the app does | Section 1 of this file |
| Exact file columns or split rules | Section 4 of this file; `Shivam.md` |
| Function signatures the app calls | Section 5 of this file |
| Experiment, model and metric names | Section 6 of this file |
| Who delivers what by when | Sections 2 and 7 of this file |
| How to evaluate a ranking model | `Aditi.md` (protocols), `Aditya.md` (metric functions) |
| How swaps and nutrition effects work | `Shoumik.md` |
| How data is cleaned and why | `Shivam.md` |
| Pantry retrieval and query construction | `Shivam.md` |
| How to submit, export, record | `Aditya.md` |
| What the graders look for | Section 10 of this file; `Aditya.md` (rubric) |

---

## 15. Communication rules

* A short daily check-in (5 minutes) with three questions: what is done, what is next, what is blocking.
* Post every hand-off in the team chat ("splits v1 ready", "metrics v1 ready", "API ready") with the file path.
* Ask before changing a shared file or a function signature; tell everyone when you do.
* Day 4 checkpoint (baselines logged) and Day 7 gate (baseline and actual logged) are team meetings.
* Everyone reads the whole video script once before recording, so the story is consistent.

---

## 16. Glossary

* **Baseline:** the closest simple model used for comparison.
* **Actual model:** the advanced model we propose.
* **BPR:** Bayesian Personalized Ranking; trains embeddings so liked items score higher than unseen ones.
* **Feature-augmented BPR:** BPR whose item vector also uses the item's content (ingredients, tags).
* **Cold-start:** items (or users) with no interactions in the training data.
* **Warm:** items and users with training interactions.
* **5-core filter:** repeatedly drop users and items with fewer than 5 interactions.
* **Leave-one-out by time:** each user's latest positive is the test item, the one before is validation.
* **HR@k / NDCG@k:** hit rate and normalized discounted cumulative gain in the top k.
* **Pairwise accuracy:** probability that a held-out positive scores higher than a random negative.
* **Jaccard:** size of the intersection divided by size of the union.
* **PMI:** pointwise mutual information; how much more often two things co-occur than by chance.
* **Staples:** very common ingredients (salt, water, oil and similar) removed before matching.
* **Clean pair:** a Recipe Pairs entry that differs by exactly one ingredient swap.
* **Gate:** the Day 7 checkpoint that decides whether stretch goals go ahead.
