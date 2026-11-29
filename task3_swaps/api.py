"""Step 9: the functions Aditya's app calls (signatures from complete_guide.md section 5).

Models and tables load on the first call (or in `warm_up()`), not at import, so importing
this module never fails; a missing file raises one clear error at that first call.
Recipes are looked up in Recipe Pairs' recipe table (459K Food.com recipes). A Food.com
recipe missing from it falls back to the shared processed table, whose ingredients went
through shared.text.normalize_ingredient; names that normalize differently from Recipe
Pairs (e.g. "all purpose flour" vs "flour") are skipped.
"""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd

from task3_swaps.config import MODELS, PROCESSED, RAW, REPO

# Everything the API reads. data/ and models/ are not in git: they come from the team Drive.
REQUIRED_FILES = [
    MODELS / "swap_tables.pkl", MODELS / "ingredient_w2v.model", MODELS / "ctx_mlp.pt",
    MODELS / "nutrition.pkl", MODELS / "empirical_effects.parquet",
    MODELS / "recipe_nutrition.parquet",
    RAW / "recipes.parquet", PROCESSED / "recipes.parquet",
]


def _check_files():
    missing = [str(p.relative_to(REPO)) for p in REQUIRED_FILES if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Task 3 files missing: " + ", ".join(missing)
            + ". Download them from the team Drive into data/ and models/ (README: 'Task 3 files').")


@lru_cache(maxsize=1)
def _load():
    """Load the models and the recipe table once; later calls reuse them."""
    _check_files()
    from task3_swaps.gain import SwapEngine
    from task3_swaps.pairs import load_recipes

    engine = SwapEngine("mlp")
    ingredients = load_recipes(("id", "ingredients")).set_index("id")["ingredients"]
    foodcom = pd.read_parquet(PROCESSED / "recipes.parquet",
                              columns=["recipe_id", "ingredients"]).set_index("recipe_id")["ingredients"]
    foodcom = foodcom[~foodcom.index.isin(ingredients.index)]
    return SimpleNamespace(engine=engine, ingredients=pd.concat([ingredients, foodcom]))


def warm_up() -> None:
    """Called once by the app at startup: loads everything and runs one real query, so a
    missing file or a broken model shows up now, not on the first click."""
    suggest_swaps(_load().ingredients.index[0], top_k=1)


def suggest_swaps(recipe_id: int, targets: dict | None = None, top_k: int = 5,
                  diet: list[str] | None = None) -> list[dict]:
    """Each dict: {"ingredient_from", "ingredient_to", "plausibility",
    "effect": {nutrient: delta}, "gain", "score"}. targets=None ranks by plausibility.

    `diet` is passed to the scorer as the target category (e.g. "vegan", "dairy_free"),
    which steers it toward swaps cooks made for that diet. It is not a hard filter
    until shared/diet.py (Shivam, stretch) exists. Unknown recipe -> [].
    """
    state = _load()
    if recipe_id not in state.ingredients.index:
        return []
    engine = state.engine
    ing_ids = np.array([engine.idx[x] for x in state.ingredients[recipe_id] if x in engine.idx], dtype=int)
    if len(ing_ids) == 0:
        return []
    return engine.suggest(ing_ids, targets, top_k, cats=diet or (), recipe_id=recipe_id)


def predict_nutrition(ingredients: list[str]) -> dict:
    """{nutrient: predicted value} from the regression model; unknown ingredients are skipped."""
    from task3_swaps.nutrition import NUTRIENTS, multi_hot

    engine = _load().engine
    known = [[x for x in ingredients if x in engine.idx]]
    pred = engine.reg.predict(multi_hot(known, engine.idx))[0]
    return {n: float(v) for n, v in zip(NUTRIENTS, pred)}
