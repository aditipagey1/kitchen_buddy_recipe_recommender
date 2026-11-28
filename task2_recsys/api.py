"""Task 2 demo API: "Cooked before, try this".

    from task2_recsys.api import recommend_similar
    recommend_similar([71373, 22782], top_k=5)

Model: a user who is not in any trained model is folded in from the recipes they liked.
score(recipe) = z(log(1 + likes)) + alpha * z(content similarity), where the content similarity is the
mean of the top-`top_m` cosine similarities to the liked recipes (item vectors are TF-IDF over core
ingredients and tags plus a small nutrition block). Taking the nearest few liked recipes instead of one
averaged profile avoids blurring a user with several unrelated tastes; with top_m or fewer liked
recipes the two are the same calculation. z() is taken over all candidates.
Candidates are the 37,851 recipes that survived the 5-core filter (the ones this model has features for).

Artifacts come from `python -m task2_recsys.artifacts` and are loaded once.
"""

import json

import numpy as np
import scipy.sparse as sp

from task2_recsys.config import MODELS_DIR

N_EXPLAIN = 5
_STATE = None


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-8)


def _load():
    global _STATE
    if _STATE is None:
        meta = json.loads((MODELS_DIR / "api_meta.json").read_text())
        items = np.load(MODELS_DIR / "api_items.npz")
        names = json.loads((MODELS_DIR / "recipe_names.json").read_text())
        recipe_ids = items["recipe_ids"]
        _STATE = {
            "alpha": meta["alpha"], "top_m": meta.get("top_m", 10),
            "n_ing": meta["n_ing"], "n_tag": meta["n_tag"],
            "X": sp.load_npz(MODELS_DIR / "item_content_tfidf.npz").tocsr(),
            "recipe_ids": recipe_ids, "rid_to_idx": {int(r): i for i, r in enumerate(recipe_ids)},
            "zpop": _z(np.log1p(items["item_pop"].astype(float)) if meta.get("pop_transform") == "log1p"
                       else items["item_pop"].astype(float)),
            "ing_idx": items["ing_idx"], "tag_idx": items["tag_idx"],
            "names": [names.get(str(int(r)), "") for r in recipe_ids],
            "ing_names": meta["ingredient_names"], "ing_freq": meta["ingredient_freq"],
            "ing_near": meta.get("ing_neighbours", {}),
            "tag_names": meta["tag_names"], "tag_freq": meta["tag_freq"],
        }
    return _STATE


def _shared(row, pad, liked_ids, freq, names, near=None):
    """Ids a recommended recipe shares with the liked set, rarest first, as names.

    If `near` (ingredient id -> [(near id, similarity)]) is given and there are few exact matches,
    near matches fill the rest, written as "monterey jack cheese (like cheddar cheese)".
    """
    ids = [int(i) for i in row if i != pad and int(i) in liked_ids]
    ids.sort(key=lambda i: freq[i])
    out = [names[i] for i in ids[:N_EXPLAIN]]
    if near is None or len(out) >= N_EXPLAIN:
        return out
    extra = []
    for i in (int(i) for i in row if i != pad and int(i) not in liked_ids):
        hits = [(sim, j) for j, sim in near.get(str(i), []) if j in liked_ids]
        if hits:
            sim, j = max(hits)
            extra.append((sim, f"{names[i]} (like {names[j]})"))
    extra.sort(reverse=True)
    return out + [text for _, text in extra[:N_EXPLAIN - len(out)]]


def _diet_filter():
    try:
        from shared.diet import passes_diet          # Shivam's stretch; ignored if absent
        return passes_diet
    except ImportError:
        return None


def recommend_similar(liked_recipe_ids: list[int], top_k: int = 10,
                      exclude_ids: list[int] | None = None,
                      diet: list[str] | None = None) -> list[dict]:
    """Each dict: {"recipe_id", "name", "score", "shared_ingredients", "shared_tags"}.
    Returns [] when none of the liked recipes is known or nothing qualifies."""
    s = _load()
    liked = sorted({s["rid_to_idx"][int(r)] for r in (liked_recipe_ids or []) if int(r) in s["rid_to_idx"]})
    if not liked or top_k <= 0:
        return []
    sim = np.asarray((s["X"] @ s["X"][liked].T).todense())        # (n_items, n_liked) cosine similarities
    m = min(s["top_m"], sim.shape[1])
    score = s["zpop"] + s["alpha"] * _z(np.sort(sim, axis=1)[:, -m:].mean(axis=1))

    blocked = set(liked) | {s["rid_to_idx"][int(r)] for r in (exclude_ids or []) if int(r) in s["rid_to_idx"]}
    score[list(blocked)] = -np.inf
    passes = _diet_filter() if diet else None
    order = np.argsort(-score)[: max(top_k * 50, 500) if passes else top_k]

    liked_ing = {int(i) for r in liked for i in s["ing_idx"][r] if i != s["n_ing"]}
    liked_tag = {int(i) for r in liked for i in s["tag_idx"][r] if i != s["n_tag"]}
    out = []
    for i in order:
        if not np.isfinite(score[i]):
            break
        rid = int(s["recipe_ids"][i])
        if passes and not passes(rid, diet):
            continue
        out.append({"recipe_id": rid, "name": s["names"][i], "score": float(score[i]),
                    "shared_ingredients": _shared(s["ing_idx"][i], s["n_ing"], liked_ing, s["ing_freq"],
                                                  s["ing_names"], near=s["ing_near"]),
                    "shared_tags": _shared(s["tag_idx"][i], s["n_tag"], liked_tag, s["tag_freq"], s["tag_names"])})
        if len(out) == top_k:
            break
    return out


try:                                  # load once at import so the app's first call is fast
    _load()
except FileNotFoundError:             # artifacts not built yet; loaded on the first call instead
    pass
