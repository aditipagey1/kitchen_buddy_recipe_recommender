"""Save everything the app needs so it never has to retrain or reread the big data files.

    python -m task2_recsys.artifacts

Writes to models/task2/:
  recipe_names.json          recipe_id -> name
  item_content_tfidf.npz     (n_items x features) unit-length TF-IDF vectors of core ingredients and tags
  api_items.npz              recipe_ids (by item_idx), item_pop, ing_idx, tag_idx
  api_meta.json              blend weight alpha, vocabulary names and frequencies
"""

import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from data_pipeline.paths import PROCESSED_DIR
from shared.io import load_split, load_vocab
from task2_recsys.config import MODELS_DIR
from task2_recsys.data import load_content_features, load_task2
from task2_recsys.models import ContentProfile
from task2_recsys.run_experiments import selected_alpha
from task2_recsys.w2v import neighbours

# Blend weight used by the app. NOT the validation-rule value (0.25): that one gives nearly the same list to
# every user. 2.0 was chosen from the personalization table and example recommendations (outcome_analysis.md).
APP_ALPHA = 2.0
APP_NUT_WEIGHT = 0.1   # selected on cold half A (profile sweep)
APP_EMB_WEIGHT = 0.25  # soft ingredient matching; measured indistinguishable from exact on cold half B
APP_TOP_M = 10
NEAR_MATCH_MIN_SIM = 0.6   # only call two ingredients a near match above this Word2Vec similarity         # score by the mean of the top-10 similarities to liked recipes, not the average profile


def build() -> None:
    d = load_task2()
    f = load_content_features(d.n_items)
    content = ContentProfile(d, f, nut_weight=APP_NUT_WEIGHT, emb_weight=APP_EMB_WEIGHT)
    maps = load_split("task2_id_maps")["recipe_id_to_idx"]
    recipe_ids = np.zeros(d.n_items, dtype=np.int64)
    for rid, idx in maps.items():
        recipe_ids[idx] = int(rid)
    names = pd.read_parquet(PROCESSED_DIR / "recipes.parquet", columns=["recipe_id", "name"])
    names = names[names["recipe_id"].isin(set(recipe_ids.tolist()))]
    ing, tag = load_vocab("ingredient"), load_vocab("tag")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "recipe_names.json").write_text(
        json.dumps({str(r): str(n) for r, n in zip(names["recipe_id"], names["name"])}))
    sp.save_npz(MODELS_DIR / "item_content_tfidf.npz", sp.csr_matrix(content.X))
    np.savez_compressed(MODELS_DIR / "api_items.npz", recipe_ids=recipe_ids, item_pop=d.item_pop,
                        ing_idx=f.ing_idx, tag_idx=f.tag_idx)
    (MODELS_DIR / "api_meta.json").write_text(json.dumps({
        "alpha": APP_ALPHA, "pop_transform": "log1p", "top_m": APP_TOP_M, "nut_weight": APP_NUT_WEIGHT, "emb_weight": APP_EMB_WEIGHT,
        "alpha_validation_rule": selected_alpha("hybrid_logpop_content", "task2_hybrid_logpop_curves.json"),
        "n_ing": f.n_ing, "n_tag": f.n_tag,
        "ingredient_names": ing["id_to_ingredient"], "ingredient_freq": ing["freq"],
        "tag_names": tag["id_to_tag"], "tag_freq": tag["freq"],
        "ing_neighbours": {str(k): [[j, round(sim, 3)] for j, sim in v if sim >= NEAR_MATCH_MIN_SIM]
                           for k, v in neighbours(topn=5).items()}}))
    print(f"wrote API artifacts for {d.n_items:,} recipes to {MODELS_DIR} (alpha = {APP_ALPHA})")


if __name__ == "__main__":
    build()
