"""Step 9: the functions Aditya's app calls (signatures from complete_guide.md section 5).

Models load once, at import. Recipes are looked up in Recipe Pairs' recipe table
(459K Food.com recipes, ingredients normalized with shared.text.normalize_ingredient).
A Food.com recipe missing from it falls back to the shared processed table, normalized
the same way; Food.com ingredient names Task 3 never saw in Recipe Pairs (e.g.
"winter squash", where Recipe Pairs says "squash") are skipped.
"""
import numpy as np
import pandas as pd

from task3_swaps.gain import SwapEngine
from task3_swaps.nutrition import NUTRIENTS, multi_hot
from task3_swaps.config import PROCESSED
from task3_swaps.pairs import load_recipes

_engine = SwapEngine("mlp")
_ingredients = load_recipes(("id", "ingredients")).set_index("id")["ingredients"]
_foodcom = pd.read_parquet(PROCESSED / "recipes.parquet",
                           columns=["recipe_id", "ingredients"]).set_index("recipe_id")["ingredients"]
_foodcom = _foodcom[~_foodcom.index.isin(_ingredients.index)]
_ingredients = pd.concat([_ingredients, _foodcom])


def warm_up() -> None:
    """Called once by the app at startup. The models and tables load at import, so this
    runs one real query to fail now, not on the first click."""
    first = _ingredients.index[0]
    suggest_swaps(first, top_k=1)


def suggest_swaps(recipe_id: int, targets: dict | None = None, top_k: int = 5,
                  diet: list[str] | None = None) -> list[dict]:
    """Each dict: {"ingredient_from", "ingredient_to", "plausibility",
    "effect": {nutrient: delta}, "gain", "score"}. targets=None ranks by plausibility.

    `diet` is passed to the scorer as the target category (e.g. "vegan", "dairy_free"),
    which steers it toward swaps cooks made for that diet. It is not a hard filter
    until shared/diet.py (Shivam, stretch) exists. Unknown recipe -> [].
    """
    if recipe_id not in _ingredients.index:
        return []
    ing_ids = np.array([_engine.idx[x] for x in _ingredients[recipe_id] if x in _engine.idx], dtype=int)
    if len(ing_ids) == 0:
        return []
    return _engine.suggest(ing_ids, targets, top_k, cats=diet or (), recipe_id=recipe_id)


def predict_nutrition(ingredients: list[str]) -> dict:
    """{nutrient: predicted value} from the regression model; unknown ingredients are skipped."""
    known = [[x for x in ingredients if x in _engine.idx]]
    pred = _engine.reg.predict(multi_hot(known, _engine.idx))[0]
    return {n: float(v) for n, v in zip(NUTRIENTS, pred)}
