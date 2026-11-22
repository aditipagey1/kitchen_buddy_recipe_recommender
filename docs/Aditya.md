# Aditya: shared evaluation code, demo app, related work, slides, video, and submission

Role: medium load (D), but you are the integrator. Your code is used by everyone, and you own the final deliverables. Read `complete_guide.md` first for the shared contracts. This file is your detailed to-do list.

---

## 1. What you own

| Item | Detail |
| --- | --- |
| Shared code | `shared/metrics.py`, `shared/results.py`, `shared/plotting.py` (**due end of Day 2**) |
| Repo skeleton | Folder layout, `README`, environment file, results logging (**Day 1**) |
| Related work | Reading, comparison table, the 2-minute related-work segment |
| Demo app | Streamlit (or Gradio) front end with two tabs, health sliders, diet selector |
| Merge | Combine the four notebooks into one `workbook.ipynb`, export `workbook.html` |
| Presentation | Slides, 20-minute video, mp4 export, link, `video_url.txt` |
| Submission | Gradescope uploads, autograder checks, peer grading for the team |
| Video segments | Task introduction (about 3 minutes), shared evaluation methodology (about 1 minute), related work (about 2 minutes), demo and stretch (about 2 minutes) |

Your notebook: `notebooks/aditya_eval_related.ipynb`. Your code: `shared/`, `app/`.

---

## 2. Inputs you receive

* From **Shivam** (Day 2): processed data, splits, `shared/io.py`, `shared/text.py`, query-set logic for Task 1.
* From **Aditi** (Day 6): `task2_recsys/api.py` with `recommend_similar`.
* From **Shoumik** (Day 6): `task3_swaps/api.py` with `suggest_swaps`, `predict_nutrition`, optional `task3_swaps/textgen.py` with `rewrite_steps`.
* From **Shivam** (Day 6): `task1_retrieval/api.py` with `recommend_from_pantry`; optional `shared/diet.py`.
* Everyone: results rows in `results/results.jsonl` and a finished notebook section by Day 8.

---

## 3. Step-by-step plan

### Step 0: Repo skeleton (Day 1)

1. Create the layout from `complete_guide.md` (section "Repo layout"): `data/`, `shared/`, `task1_retrieval/`, `task2_recsys/`, `task3_swaps/`, `app/`, `models/`, `results/`, `notebooks/`, `docs/`.
2. Put the five md files in `docs/`.
3. Create `environment.yml` or `requirements.txt` with: `numpy, pandas, pyarrow, scipy, scikit-learn, torch, gensim, matplotlib, seaborn, streamlit, jupyter, nbconvert, tqdm`, plus `transformers, datasets` for the stretch. Everyone installs the same file.
4. Add a `README.md` explaining how to set up and where each person's code lives.
5. Share the repo with the team (private GitHub or a shared drive). Agree: each person works in their own folders; only you and Shivam touch `shared/`.

### Step 1: `shared/metrics.py` (Day 1 to 2, due end of Day 2)

Implement and unit-test these functions on toy examples (hand-computed answers). Everyone imports them, so keep signatures stable.

```python
def rank_of_target(scores: np.ndarray, target_idx: int,
                   exclude_idx: np.ndarray | None = None, rng=None) -> int:
    """1-based rank of target among candidates; excluded items ignored; ties broken randomly."""

def hit_rate_at_k(ranks: np.ndarray, k: int) -> float          # mean(ranks <= k)
def ndcg_at_k(ranks: np.ndarray, k: int) -> float              # mean(1/log2(rank+1) if rank <= k else 0)
def mrr(ranks: np.ndarray) -> float                            # mean(1/rank)
def pairwise_accuracy(pos_scores, neg_scores) -> float         # P(pos > neg), ties count 0.5
def mse(y_true, y_pred) -> float
def r2(y_true, y_pred) -> float
def set_precision_recall_at_k(pred_lists, true_sets, k) -> tuple[float, float]
def bootstrap_ci(values, stat=np.mean, n_boot=1000, alpha=0.05, seed=258) -> tuple[float, float]
def bucket_users(train_counts: np.ndarray, quantiles=(1/3, 2/3)) -> np.ndarray  # "light" | "medium" | "heavy"
```

Notes:

* With one held-out item per user, Recall@k equals hit rate; keep a `recall_at_k = hit_rate_at_k` alias so Task 1 can use that name.
* Use `rank = 1 + (number of candidates with a strictly greater score) + random share of ties`.
* Vectorize where possible (users in batches) so evaluation on 100k+ users takes seconds on a GPU or CPU.
* Write tests in `shared/tests_metrics.py` and run them before announcing "metrics v1".

### Step 2: `shared/results.py` and `shared/plotting.py` (Day 2)

```python
def log_result(task: str, experiment: str, model: str, metric: str, value: float,
               ci: tuple[float, float] | None = None, n: int | None = None,
               seed: int | None = None, extra: dict | None = None) -> None:
    """Append one JSON line to results/results.jsonl."""

def load_results() -> pd.DataFrame
def results_table(task: str, experiment: str, metrics: list[str]) -> pd.DataFrame  # rows = models
```

`plotting.py`: one function to set a consistent style (fonts, palette, figure size), a grouped bar chart helper with error bars from CIs, and a line chart helper. Use the same colors for the same models across the whole notebook (baseline gray, actual model one accent color).

Post "metrics v1 ready" in the team chat with a short usage example.

### Step 3: Related work (Day 2 to 5)

Goal: answer the assignment's questions: How has this dataset been used before? How has prior work approached the same or similar tasks? How do our results match or differ?

Reading list (verify citation details before you use them):

1. Majumder, Li, Ni, McAuley. *Generating Personalized Recipes from Historical User Preferences.* EMNLP 2019 (Food.com data).
2. Li, Li, Ni, McAuley. *SHARE: a System for Hierarchical Assistive Recipe Editing.* EMNLP 2022 (Recipe Pairs).
3. Rendle et al. *BPR: Bayesian Personalized Ranking from Implicit Feedback.* UAI 2009 (our baseline).
4. Kula. *Metadata Embeddings for User and Item Cold-start Recommendations* (LightFM), 2015 (the idea behind our feature-augmented model).
5. Mikolov et al. *Efficient Estimation of Word Representations in Vector Space.* 2013 (ingredient embeddings).
6. Search for two more: recipe recommendation using ingredients, and ingredient substitution or healthier recipe recommendation. Add only papers you actually read.

For each paper fill in a table in your notebook: task, dataset, method, metrics, main result, how it differs from ours. Also write one paragraph for each of the three assignment questions. Keep a note of how our task definition and metrics differ from theirs, so the final comparison is honest (different splits and metrics mean numbers are not directly comparable).

At the end (Day 8), add a short "our results vs reported results" paragraph once the numbers are final.

### Step 4: App skeleton with stubs (Day 3)

Build the app against **stub** functions with the final signatures so the real models can be plugged in on Day 6.

```python
# app/stubs.py: replace with real imports on Day 6
def recommend_from_pantry(pantry, top_k=10, diet=None): ...
def recommend_similar(liked_recipe_ids, top_k=10, exclude_ids=None, diet=None): ...
def suggest_swaps(recipe_id, targets=None, top_k=5, diet=None): ...
def rewrite_steps(recipe_id, swap): ...   # optional
```

App design (`app/app.py`, Streamlit):

* Sidebar: dietary restriction multiselect (`vegan, vegetarian, gluten_free, dairy_free, nut_free`; hidden if the stretch is not done), and a "Healthy targets" panel: for each nutrient (`calories, sugar_pdv, sodium_pdv, protein_pdv, total_fat_pdv, sat_fat_pdv, carbs_pdv`) a checkbox to include it, a direction (lower or higher), a weight slider, and an optional limit. These build the `targets` dictionary defined in `complete_guide.md`.
* **Tab 1, Spin up a recipe:** text input or multiselect for ingredients (autocomplete from `ingredient_vocab.json`); a button; a list of results with name, match score, matched and missing ingredients; under each recipe an expander "Swap suggestions" calling `suggest_swaps` with the current targets, showing `ingredient_from -> ingredient_to`, plausibility, nutrient effects, gain; optional button "Rewrite steps" calling `rewrite_steps`.
* **Tab 2, Cooked before:** search box to pick recipes the user cooked (by name), a "Recommend" button calling `recommend_similar`, and a result list with the shared ingredients as the reason.
* Use `@st.cache_resource` for loading models and tables once. Handle empty results and unknown ingredients with a clear message. Keep a "demo script" file listing 3 inputs that give interesting outputs for the video.

### Step 5: Integration check (Day 6 to 7)

1. Replace stubs with the real functions.
2. Write `integration_check.py` (run by you on request, not automatically): calls each API with 3 example inputs, checks the returned dictionaries have the documented keys, and times each call. Anything over 2 seconds goes back to the owner.
3. Run the app end to end with the demo script. Fix interface mismatches with the owners.

### Step 6: Notebook merge (Day 7 to 8)

1. Final order of sections in `workbook.ipynb`: (1) Predictive task, (2) Exploratory analysis and preprocessing (Shivam), (3) Modeling (Shivam Task 1, Aditi Task 2, Shoumik Task 3), (4) Evaluation (the same three, then your shared methodology and cross-task summary), (5) Related work (yours), (6) Demo and stretch results.
2. Merge by copying cells (or `nbmerge`), keep headings numbered and consistent with the video order.
3. Style rules for everyone: a short markdown cell above each code block saying what it does and why; no stray debug output; no huge printed tables (use `.head()`); plots with titles and axis labels; random seeds visible.
4. Run the merged notebook top to bottom once (or load saved results for slow parts, and say so). Check that every number in the notebook matches `results.jsonl`.
5. Add a table of contents cell at the top. Add a "Summary of results" cell near the top with the three baseline vs actual comparisons.

### Step 7: Export `workbook.html` (Day 9)

1. Export: `jupyter nbconvert --to html workbook.ipynb --output workbook.html`.
2. Check the first line of `workbook.html` starts with `<!DOCTYPE html>` (the autograder tests this; renaming a `.ipynb` will fail).
3. Open it in a browser and scroll through. Check that images render and the file is not enormous (reduce embedded outputs if it is).

### Step 8: Slides and rehearsal (Day 8 to 9)

Slides in this order (about 20 minutes total, with up to 10% over allowed; graders may watch at faster speed or skip the end):

| Order | Section | Minutes | Presenter |
| --- | --- | --- | --- |
| 1 | Predictive task: three tasks, evaluation, baselines, validity | 3 | Aditya (with all) |
| 2 | Exploratory analysis and preprocessing | 3 | Shivam |
| 3 | Modeling (Task 2, Task 3, Task 1) | 5 (2 + 2 + 1) | Aditi, Shoumik, Shivam |
| 4 | Evaluation (Task 2, Task 3, Task 1, shared methodology) | 5 (1.5 + 1.5 + 1 + 1) | Aditi, Shoumik, Shivam, Aditya |
| 5 | Related work | 2 | Aditya |
| 6 | Demo and stretch goals | 2 | Aditya (with Shoumik for text generation) |

Rules:

* Each section must be very obvious to graders: a title slide per section and the same section names as in the notebook.
* Speak while the notebook cells are on screen when explaining code, as graders follow along in the notebook.
* Everyone presents their own work in their own words. The rubric gives a 1 if the presentation "seems automatically generated" or does not match the code.
* Do one full rehearsal with a timer; cut anything over time.

### Step 9: Record and export the video (Day 9 to 10)

1. Record with Zoom or OBS (screen plus voice). Record each section as a separate clip if that is easier, then join them.
2. Export as mp4 with a common codec, for example:
   `ffmpeg -i input.mov -c:v libx264 -preset veryfast -crf 23 -c:a aac output.mp4`
3. Play it on a different machine to check it works on "normal" hardware (an unusual codec has caused problems for past students).
4. Check the file is larger than 1 MB.
5. Upload to Google Drive, set sharing to "anyone with the link", copy the link. It should look like `https://drive.google.com/file/d/FILE_ID/view?usp=drive_link`. A public YouTube link also works.
6. Put the link as a **single line** in `video_url.txt`.

### Step 10: Submit (Day 10, before the Gradescope deadline)

1. Confirm the exact deadline on Gradescope (the assignment says tentatively Tuesday of week 10). Late submissions are not accepted.
2. Upload exactly two files: `workbook.html` and `video_url.txt`.
3. The autograder checks: the video link is downloadable, the file is larger than 1 MB, it is of type `video/mp4`, and `workbook.html` is an HTML file. (For a YouTube link, no further checks are run, but the video must be publicly viewable.) The assignment PDF includes a sample verification script; you can adapt its logic to test locally. Ask the team before running any script.
4. Open the Drive link in a private window to verify it plays.

### Step 11: Peer grading (about one week later)

1. Start by uploading an empty `responses.txt` to the peer grading assignment on Gradescope.
2. The autograder prints your assignments and instructions. Grade each using the rubric below, then re-upload the completed `responses.txt`. The autograder checks format and gives 4 marks if valid.
3. Confirm with the course staff or Gradescope whether each team member must do peer grading individually. Assume yes unless told otherwise.

**Rubric the graders will use for each of the five sections (0 to 5):**

* 0: not covered. 1: covered but errors, hard to follow, video does not match code, or seems automatically generated. 2: superficial, missing key comparisons. 3: minimally acceptable. 4: feature-complete, results make sense, tradeoffs explained, easy to follow (expected to be the most common grade). 5: above and beyond.

---

## 4. Your own notebook content

`notebooks/aditya_eval_related.ipynb` should contain:

1. **Predictive task section:** the three tasks, how each is evaluated, the baselines, how validity is assessed; a summary table of baseline vs actual for each component.
2. **Shared evaluation methodology:** the metrics (formulas, why NDCG, why pairwise accuracy, why sampled cold protocol), bootstrap confidence intervals, split design, ties handling, leakage checks.
3. **Cross-task summary:** one table pulling the main number for each component from `results.jsonl` (baseline vs actual, with CIs) and one sentence of interpretation each.
4. **Related work:** the reading table, the three paragraphs and the comparison with our results.
5. **Demo section:** screenshots of the app and a table of demo inputs and outputs; stretch results (dietary filter agreement from Shivam, text generation from Shoumik).
6. **Limitations and future work:** one honest paragraph.

---

## 5. What the end of your tasks must look like

- [ ] `shared/metrics.py`, `shared/results.py`, `shared/plotting.py` with tests, used by all.
- [ ] `results/results.jsonl` has complete rows for all three tasks (check against each owner's list).
- [ ] The app runs locally, both tabs, with real models, in under 2 seconds per request.
- [ ] `workbook.ipynb` and `workbook.html` (valid HTML) with consistent numbering and numbers matching results.
- [ ] A 20-minute (up to about 22) mp4, plays on another machine, larger than 1 MB, link in `video_url.txt`.
- [ ] Both files uploaded to Gradescope before the deadline.
- [ ] Peer grading done for everyone in the team.

---

## 6. How your work joins the others

| Teammate | What they take from you | What you take from them |
| --- | --- | --- |
| Shivam | Metric functions, plotting style, results logger | Data, splits, query sets, `recommend_from_pantry`, diet filter, exploratory section |
| Aditi | Metric functions, results logger, plotting style | `recommend_similar`, results, Task 2 sections, video segment |
| Shoumik | Metric functions, results logger, plotting style | `suggest_swaps`, `predict_nutrition`, optional `rewrite_steps`, results, Task 3 sections, video segment |

Hand-off deadlines: metrics v1 by end of Day 2; app skeleton with stubs by Day 3; real APIs from owners by Day 6; merged notebook by Day 8; video recorded by Day 10 morning; submission before the Gradescope deadline.

---

## 7. Time plan

| Day | Work |
| --- | --- |
| 1 | Repo skeleton, environment file, README, start metrics |
| 2 | Metrics v1 with tests, results logger, plotting helpers (**deadline**) |
| 3 | App skeleton with stubs, start reading papers |
| 4 | Checkpoint: check everyone's baseline rows in `results.jsonl`; related work table |
| 5 to 6 | Integrate real APIs, integration check, demo script |
| 7 | Gate meeting: baseline and actual evaluated and logged for all three tasks. Decide whether stretch goals go ahead |
| 7 to 8 | Merge notebooks, summary tables, related work paragraphs, slides |
| 9 | Export HTML, full rehearsal, record |
| 10 | Convert to mp4, upload, check links, submit, buffer for fixes |

---

## 8. Pitfalls checklist

* Changing a metric function signature after others started using it.
* Different people using different seeds or protocols for the same metric. Everyone must use `shared/metrics.py`.
* The video not matching the notebook (a score of 1).
* Recording before the numbers are final.
* An unusual video codec, a Drive link that is not "anyone with the link", or a `video_url.txt` with extra lines.
* Renaming `.ipynb` to `.html` instead of exporting.
* Going over time: 20 minutes plus about 10% at most.
* Leaving the app dependent on code that retrains models at start-up. It should load saved artifacts only.
* Submitting late. Late submissions are not accepted.

## 9. Gate meeting checklist (Day 7)

For each task, check: baseline evaluated; actual model evaluated on the same data; numbers logged with CIs; notebook section drafted. If all three pass, stretch goals (dietary filters, text generation) go ahead. If not, cut stretch goals and use the time on evaluation depth.
