"""
Placeholder versions of the model functions the app calls (owner: Aditya).

They have exactly the signatures and return formats fixed in
docs/complete_guide.md section 5, but return made-up results. The app uses
them for any component whose real code or data is not available yet, so the
app can be built and tested before every model is finished.

Teammates: your real function must return dictionaries with exactly these keys.
"""

SAMPLE_RECIPES = {
    101: {"name": "garlic butter pasta", "ingredients": ["spaghetti", "butter", "garlic", "parmesan cheese", "parsley"]},
    102: {"name": "chicken fried rice", "ingredients": ["rice", "chicken breast", "egg", "soy sauce", "green onion", "peas"]},
    103: {"name": "tomato basil soup", "ingredients": ["tomato", "onion", "garlic", "basil", "vegetable broth", "heavy cream"]},
    104: {"name": "banana oat pancakes", "ingredients": ["banana", "rolled oats", "egg", "milk", "baking powder", "sugar"]},
    105: {"name": "black bean tacos", "ingredients": ["black beans", "tortillas", "onion", "cumin", "cheddar cheese", "salsa"]},
    106: {"name": "lemon herb salmon", "ingredients": ["salmon", "lemon", "garlic", "dill", "olive oil"]},
    107: {"name": "chocolate chip cookies", "ingredients": ["flour", "butter", "sugar", "brown sugar", "egg", "chocolate chips"]},
    108: {"name": "vegetable stir fry", "ingredients": ["broccoli", "carrot", "bell pepper", "soy sauce", "garlic", "ginger"]},
}

SAMPLE_INGREDIENTS = sorted({i for r in SAMPLE_RECIPES.values() for i in r["ingredients"]})

# Made-up swaps: (from, to, plausibility, effect on nutrients)
_SAMPLE_SWAPS = {
    "butter": [("olive oil", 0.82, {"sat_fat_pdv": -12.0, "calories": -15.0}),
               ("greek yogurt", 0.55, {"sat_fat_pdv": -14.0, "calories": -60.0, "protein_pdv": 4.0})],
    "heavy cream": [("milk", 0.78, {"calories": -90.0, "sat_fat_pdv": -20.0}),
                    ("greek yogurt", 0.61, {"calories": -70.0, "protein_pdv": 6.0})],
    "sugar": [("honey", 0.70, {"sugar_pdv": -2.0, "calories": -5.0}),
              ("applesauce", 0.52, {"sugar_pdv": -10.0, "calories": -40.0})],
    "rice": [("brown rice", 0.88, {"carbs_pdv": -1.0, "protein_pdv": 1.0}),
             ("cauliflower rice", 0.60, {"calories": -150.0, "carbs_pdv": -12.0})],
    "soy sauce": [("low sodium soy sauce", 0.92, {"sodium_pdv": -35.0})],
    "cheddar cheese": [("reduced fat cheddar", 0.85, {"sat_fat_pdv": -8.0, "calories": -30.0})],
    "spaghetti": [("whole wheat spaghetti", 0.86, {"carbs_pdv": -2.0, "protein_pdv": 2.0})],
}


def recommend_from_pantry(pantry: list[str], top_k: int = 10, diet: list[str] | None = None) -> list[dict]:
    """Placeholder for task1_retrieval.api.recommend_from_pantry."""
    have = {p.strip().lower() for p in pantry or () if p.strip()}
    if not have:
        return []
    out = []
    for rid, r in SAMPLE_RECIPES.items():
        matched = [i for i in r["ingredients"] if i in have]
        if not matched:
            continue
        coverage = len(matched) / len(r["ingredients"])
        out.append({"recipe_id": rid, "name": r["name"], "score": round(coverage, 3), "coverage": coverage,
                    "matched": matched, "missing": [i for i in r["ingredients"] if i not in have]})
    return sorted(out, key=lambda d: -d["score"])[:top_k]


def recommend_similar(liked_recipe_ids: list[int], top_k: int = 10, exclude_ids: list[int] | None = None,
                      diet: list[str] | None = None) -> list[dict]:
    """Placeholder for task2_recsys.api.recommend_similar."""
    liked = [SAMPLE_RECIPES[i] for i in liked_recipe_ids or () if i in SAMPLE_RECIPES]
    if not liked:
        return []
    liked_ings = {i for r in liked for i in r["ingredients"]}
    skip = set(liked_recipe_ids) | set(exclude_ids or ())
    out = []
    for rid, r in SAMPLE_RECIPES.items():
        if rid in skip:
            continue
        shared = [i for i in r["ingredients"] if i in liked_ings]
        if not shared:
            continue
        out.append({"recipe_id": rid, "name": r["name"], "score": round(len(shared) / len(r["ingredients"]), 3),
                    "shared_ingredients": shared, "shared_tags": ["easy"] if shared else []})
    return sorted(out, key=lambda d: -d["score"])[:top_k]


def suggest_swaps(recipe_id: int, targets: dict | None = None, top_k: int = 5,
                  diet: list[str] | None = None) -> list[dict]:
    """Placeholder for task3_swaps.api.suggest_swaps.
    gain = sum over targeted nutrients of weight * (improvement in the wanted direction)."""
    recipe = SAMPLE_RECIPES.get(recipe_id)
    if recipe is None:
        return []
    targets = targets or {}
    out = []
    for ing in recipe["ingredients"]:
        for to, plaus, effect in _SAMPLE_SWAPS.get(ing, []):
            gain = 0.0
            for nutrient, t in targets.items():
                delta = effect.get(nutrient, 0.0)
                gain += t["weight"] * (-delta if t["direction"] == "lower" else delta)
            out.append({"ingredient_from": ing, "ingredient_to": to, "plausibility": plaus, "effect": effect,
                        "gain": round(gain, 2), "score": round(plaus * max(gain, 0.0), 3)})
    return sorted(out, key=lambda d: (-d["score"], -d["plausibility"]))[:top_k]


def predict_nutrition(ingredients: list[str]) -> dict:
    """Placeholder for task3_swaps.api.predict_nutrition."""
    n = len(ingredients or ())
    return {"calories": 80.0 * n, "total_fat_pdv": 5.0 * n, "sugar_pdv": 3.0 * n, "sodium_pdv": 4.0 * n,
            "protein_pdv": 4.0 * n, "sat_fat_pdv": 4.0 * n, "carbs_pdv": 3.0 * n}


def rewrite_steps(recipe_id: int, swap: dict) -> list[str]:
    """Placeholder for task3_swaps.textgen.rewrite_steps (stretch goal)."""
    return [f"(placeholder) Use {swap['ingredient_to']} instead of {swap['ingredient_from']} in every step."]
