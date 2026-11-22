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

```
pip install -r requirements.txt
```

Data and model files are **not** in git (too large). Download them from the team Google Drive into `data/` and `models/`.

Run everything **from the repo root** so imports like `from shared.metrics import ndcg_at_k` work. In notebooks (inside `notebooks/`), start with:

```python
import sys; sys.path.append("..")
```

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

## Running the app

```
streamlit run app/app.py
```
