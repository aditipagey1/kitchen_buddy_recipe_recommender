"""Task 1 demo API: pantry in, ranked recipes out.

This is the function the Streamlit app calls, with the signature fixed in
``docs/complete_guide.md`` section 5:

    from task1_retrieval.api import recommend_from_pantry
    recommend_from_pantry(["chicken breast", "rice", "soy sauce"], top_k=5)

It uses the tuned ``soft_blend`` model from ``models/task1/`` (built by
``python -m task1_retrieval.embeddings``). The artifacts load on the first call
and are then reused, so the first request costs a few seconds and every later one
about 20 ms; call ``warm_up()`` at app start to pay that cost up front.
"""

from functools import lru_cache

from shared.text import normalize_ingredient
from task1_retrieval.embeddings import load_soft_model
from task1_retrieval.retrieval import Pool, expand, explain, score
from task1_retrieval.retrieval import top_k as _best_rows

DIET_OVERSAMPLE = 5          # fetch more candidates than asked when a diet filters some out


@lru_cache(maxsize=1)
def warm_up():
    """Load the recipes, the vocabulary and the tuned model. Cached after the first call."""
    from shared.io import load_recipes, load_vocab

    recipes, vocab = load_recipes(), load_vocab("ingredient")
    sim, config = load_soft_model()
    return {"pool": Pool(recipes, vocab["freq"]), "sim": sim, "config": config,
            "names": vocab["id_to_ingredient"], "to_id": vocab["ingredient_to_id"],
            "recipe_names": recipes["name"].to_numpy()}


def _passes_diet(recipe_id, diet):
    """True unless the diet stretch exists and rules this recipe out."""
    try:
        from shared.diet import passes_diet
    except ImportError:
        return True
    return passes_diet(recipe_id, diet)


def recommend_from_pantry(pantry: list[str], top_k: int = 10,
                          diet: list[str] | None = None) -> list[dict]:
    """Recipes ranked by how well they can be cooked from ``pantry``.

    Each dict carries exactly the keys the code contract promises:
    ``recipe_id, name, score, coverage, matched, missing``. ``coverage`` is the
    share of the recipe's core ingredients the pantry holds outright; ``matched``
    names a soft match as ``"vanilla (for vanilla extract)"``; ``missing`` lists
    the core ingredients nothing in the pantry speaks for.

    Ingredient strings are normalized with ``normalize_ingredient``; anything not
    in the vocabulary is ignored. An empty or entirely unknown pantry returns an
    empty list rather than raising, as does an unknown diet.
    """
    state = warm_up()
    pool, sim, lam = state["pool"], state["sim"], state["config"]["lambda"]

    pantry_ids = []
    for raw in pantry or ():
        ingredient = state["to_id"].get(normalize_ingredient(raw))
        if ingredient is not None and ingredient not in pantry_ids:
            pantry_ids.append(ingredient)
    if not pantry_ids or top_k < 1:
        return []

    q = expand([pantry_ids], pool.vocab_size, sim)
    scores = score(pool, q, [len(pantry_ids)], "soft_blend", lam)[:, 0]
    overlap = (pool.R @ expand([pantry_ids], pool.vocab_size))[:, 0]

    wanted = top_k * DIET_OVERSAMPLE if diet else top_k
    out = []
    for row in _best_rows(scores[:, None], wanted)[:, 0]:
        recipe_id = int(pool.recipe_ids[row])
        if diet and not _passes_diet(recipe_id, diet):
            continue
        matched, missing = explain(pool, pantry_ids, row, state["names"], sim)
        out.append({
            "recipe_id": recipe_id,
            "name": str(state["recipe_names"][row]),
            "score": float(scores[row]),
            "coverage": float(overlap[row] / max(pool.row_len[row], 1)),
            "matched": matched,
            "missing": missing,
        })
        if len(out) == top_k:
            break
    return out
