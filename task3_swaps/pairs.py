"""Steps 1, 2 and 4: pair diffs, ingredient embeddings, and aligning diffs into swaps."""
import ast
import shutil

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from scipy.optimize import linear_sum_assignment

from data_pipeline.build_processed import normalize_ingredients
from shared.io import load_pairs
from shared.metrics import bootstrap_ci
from shared.results import log_result
from task3_swaps.config import INTERIM, LABELS, MODELS, PROCESSED, RAW, SEED, pair_split

MAX_CHANGES = 3     # keep pairs with at most this many removed and added ingredients
MATCH_SIM = 0.55    # cosine threshold for matched swaps: 0.83 precision (n=24 kept) on the 89 hand-labelled alignments (single-thread Word2Vec run)


def load_recipes(columns=("id", "name", "ingredients", "categories")):
    """RecipePairs recipes, ingredients run through the team normalizer.

    Not the shared recipes table: for recipes in both datasets it keeps the Food.com
    ingredient list, and the two datasets name ingredients differently ("winter squash"
    vs "squash"). A pair with one recipe from each would show swaps that are only naming
    differences, so every recipe here takes its list from RecipePairs."""
    recipes = pd.read_parquet(RAW / "recipes.parquet", columns=list(columns))
    recipes["ingredients"] = normalize_ingredients(recipes["ingredients"])
    return recipes


def build_pair_diffs(recipes):
    """Diff every pair, keep the near pairs, and return (near-pair table, size crosstab)."""
    pairs = load_pairs()
    ingredients = dict(zip(recipes["id"], recipes["ingredients"].map(frozenset)))
    n_removed = np.empty(len(pairs), dtype=np.int16)
    n_added = np.empty(len(pairs), dtype=np.int16)
    keep_removed, keep_added, keep_rows = [], [], []
    for i, (b, t) in enumerate(zip(pairs["base_recipe_id"].values, pairs["target_recipe_id"].values)):
        removed = ingredients[b] - ingredients[t]
        added = ingredients[t] - ingredients[b]
        n_removed[i], n_added[i] = len(removed), len(added)
        if len(removed) <= MAX_CHANGES and len(added) <= MAX_CHANGES and (removed or added):
            keep_rows.append(i)
            keep_removed.append(sorted(removed))
            keep_added.append(sorted(added))

    sizes = pd.crosstab(pd.Series(n_removed).clip(upper=6).rename("n_removed"),
                        pd.Series(n_added).clip(upper=6).rename("n_added"))
    near = pairs.iloc[keep_rows].reset_index(drop=True)
    diffs = pd.DataFrame({
        "pair_id": near["pair_id"],
        "base_recipe_id": near["base_recipe_id"],
        "target_recipe_id": near["target_recipe_id"],
        "categories": near["pair_categories"].map(ast.literal_eval),
        "name_iou": near["name_iou"],
        "removed": keep_removed,
        "added": keep_added,
    })
    diffs["n_removed"] = diffs["removed"].map(len)
    diffs["n_added"] = diffs["added"].map(len)
    diffs["split"] = pair_split(diffs)
    return diffs, sizes


def train_embeddings(recipes, seed=SEED):
    """Word2Vec over ingredient lists. window=50 exceeds the longest list (41),
    so every ingredient sees every other one and list order does not matter."""
    return Word2Vec(recipes["ingredients"].map(list).tolist(), vector_size=100, window=50,
                    min_count=1, sg=1, epochs=10, workers=1, seed=seed)


def align(diffs, wv):
    """Turn each pair's removed/added lists into swap, removal and addition rows."""
    rows = []
    for d in diffs.itertuples(index=False):
        base = (d.pair_id, d.base_recipe_id, d.target_recipe_id, d.categories, d.split)
        if d.n_removed == 1 and d.n_added == 1:
            rows.append(base + (d.removed[0], d.added[0], "direct",
                                float(wv.similarity(d.removed[0], d.added[0]))))
            continue
        matched_r, matched_a = set(), set()
        if d.n_removed and d.n_added:
            sim = np.array([[wv.similarity(r, a) for a in d.added] for r in d.removed])
            for i, j in zip(*linear_sum_assignment(-sim)):
                if sim[i, j] >= MATCH_SIM:
                    rows.append(base + (d.removed[i], d.added[j], "matched", float(sim[i, j])))
                    matched_r.add(i)
                    matched_a.add(j)
        rows += [base + (r, None, "removal", np.nan)
                 for i, r in enumerate(d.removed) if i not in matched_r]
        rows += [base + (None, a, "addition", np.nan)
                 for j, a in enumerate(d.added) if j not in matched_a]
    return pd.DataFrame(rows, columns=["pair_id", "base_recipe_id", "target_recipe_id",
                                       "categories", "split", "ingredient_from",
                                       "ingredient_to", "method", "sim"])


def label_sample(swaps, recipes, n=100):
    """Random matched/direct alignments for hand labelling (fill the `correct` column 1/0)."""
    s = swaps[swaps["method"].isin(["direct", "matched"])].sample(n, random_state=SEED)
    names = recipes.set_index("id")["name"]
    s = s.assign(base_name=s["base_recipe_id"].map(names),
                 target_name=s["target_recipe_id"].map(names), correct="")
    return s[["pair_id", "base_name", "target_name", "categories", "ingredient_from",
              "ingredient_to", "method", "sim", "correct"]]


def main():
    for d in (PROCESSED, INTERIM, MODELS):
        d.mkdir(parents=True, exist_ok=True)
    recipes = load_recipes()
    diffs, sizes = build_pair_diffs(recipes)
    diffs.to_parquet(PROCESSED / "task3_pair_diffs.parquet")
    sizes.to_csv(INTERIM / "pair_size_crosstab.csv")
    print("near pairs:", len(diffs), "\n", diffs["split"].value_counts())

    w2v = train_embeddings(recipes)
    w2v.save(str(MODELS / "ingredient_w2v.model"))

    swaps = align(diffs, w2v.wv)
    swaps.to_parquet(PROCESSED / "task3_swaps.parquet")
    print(swaps["method"].value_counts())
    sheet = INTERIM / "alignment_label_sample.csv"
    if not sheet.exists() and LABELS.exists():     # fresh clone: start from the committed hand labels
        shutil.copy(LABELS, sheet)
    if not sheet.exists():      # never overwrite hand labels
        label_sample(swaps, recipes).to_csv(sheet, index=False)
    labels = pd.read_csv(sheet).dropna(subset=["correct"])
    kept = labels[(labels["method"] == "direct") | (labels["sim"] >= MATCH_SIM)]
    if len(kept):
        log_result("task3", "alignment", "matched", "precision", kept["correct"].mean(),
                   ci=bootstrap_ci(kept["correct"]), n=len(kept),
                   extra={"match_sim": MATCH_SIM, "labelled": len(labels)})
        print(f"alignment precision at MATCH_SIM={MATCH_SIM}: {kept['correct'].mean():.2f} (n={len(kept)})")


if __name__ == "__main__":
    main()
