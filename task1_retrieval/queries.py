"""Pantry query sets for Task 1 (spin up a recipe).

A pantry query is simulated from a real recipe: keep a random part of its core
ingredients (the pantry), hide the rest, and ask the model to find the recipe
back. ``docs/Shivam.md`` section 5 fixes the four settings used everywhere:
``masked_0.3``, ``masked_0.5``, ``masked_0.5_noise5`` and ``substitute_variant``.

    from task1_retrieval.queries import make_pantry_queries, split_ids
    test = make_pantry_queries(recipes, split_ids("test"), 0.5, SEED, n=5000)

Everything is driven by one seed, so the same call gives the same queries.
"""

import numpy as np
import scipy.sparse as sp

from data_pipeline.paths import SEED


def split_ids(split: str) -> set:
    """Recipe ids in one side of the Task 1 recipe split ("train", "val", "test")."""
    from shared.io import load_split

    s = load_split("task1_recipe_split")
    return set(s.loc[s["split"] == split, "recipe_id"])


def binary_matrix(id_lists, vocab_size: int) -> sp.csr_matrix:
    """Rows x vocabulary indicator matrix from a column of ingredient id lists.

    Shared with ``retrieval.py``, which scores against the same layout.
    """
    lists = [np.asarray(x, dtype=np.int32) for x in id_lists]
    indptr = np.cumsum([0] + [len(x) for x in lists], dtype=np.int64)
    indices = np.concatenate(lists) if lists else np.empty(0, dtype=np.int32)
    data = np.ones(len(indices), dtype=np.float32)
    return sp.csr_matrix((data, indices, indptr), shape=(len(lists), vocab_size))


def make_pantry_queries(recipes, split, mask_frac, seed, noise=0, min_core=6,
                        n=None, freq=None):
    """Simulated pantries: ``[{"recipe_id": int, "pantry_ids": list[int]}]``.

    recipes:   recipes table (needs recipe_id, core_ingredient_ids, ingredient_ids)
    split:     container of recipe ids to draw from (see ``split_ids``)
    mask_frac: share of the core ingredients hidden; the pantry keeps the rest,
               never fewer than 3 items
    noise:     extra ingredients the recipe does not use, drawn by frequency
               (requires ``freq``, the vocabulary frequencies)
    min_core:  only recipes with at least this many core ingredients qualify
    n:         sample this many queries (None keeps every eligible recipe)
    """
    rng = np.random.default_rng(seed)
    eligible = recipes[recipes["recipe_id"].isin(split)]
    eligible = eligible[eligible["core_ingredient_ids"].str.len() >= min_core]
    if n is not None and n < len(eligible):
        eligible = eligible.iloc[rng.choice(len(eligible), size=n, replace=False)]
    if noise and freq is None:
        raise ValueError("make_pantry_queries: noise padding needs the vocabulary freq")
    p = np.asarray(freq, dtype=float) / np.sum(freq) if noise else None

    queries = []
    cols = ["recipe_id", "core_ingredient_ids", "ingredient_ids"]
    for recipe_id, core, used in eligible[cols].itertuples(index=False):
        core = np.asarray(core, dtype=int)
        keep = min(len(core), max(3, int(round((1 - mask_frac) * len(core)))))
        pantry = rng.choice(core, size=keep, replace=False).tolist()
        if noise:
            weights = p.copy()
            weights[np.asarray(used, dtype=int)] = 0.0          # never pad with what the recipe uses
            drawn = rng.choice(len(weights), size=noise, replace=False, p=weights / weights.sum())
            pantry += drawn.tolist()
        queries.append({"recipe_id": int(recipe_id), "pantry_ids": [int(i) for i in pantry]})
    return queries


def pmi_neighbours(recipes, split, vocab_size, top_k=5, min_df=50):
    """``(vocab_size, top_k)`` array of each ingredient's nearest neighbours by
    co-occurrence PMI (-1 pads), from the core lists of the given split.

    Neighbours are ranked by the cosine between rows of the positive-PMI
    co-occurrence matrix, i.e. by how similar two ingredients' *contexts* are.
    Ranking by raw PMI instead would return what an ingredient is used *with*
    (parmesan -> ravioli), and would favour rare ingredients; context similarity
    returns what it could be used *instead of* (parmesan -> mozzarella), which is
    what a substitute pantry needs. Candidates appear in at least ``min_df``
    recipes, so a swap is never an ingredient nobody cooks with.

    Used only to build the substitute variant. It deliberately does NOT use the
    Word2Vec vectors ``soft_blend`` is built on: scoring a model on substitutes
    drawn from its own embeddings would be circular.
    """
    R = binary_matrix(recipes[recipes["recipe_id"].isin(split)]["core_ingredient_ids"], vocab_size)
    counts = np.asarray((R.T @ R).todense(), dtype=np.float32)
    df = np.asarray(R.sum(axis=0)).ravel()
    np.fill_diagonal(counts, 0.0)
    marginal = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ppmi = np.log(counts * counts.sum() / (marginal * marginal.T))
    ppmi = np.nan_to_num(ppmi, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)
    ppmi /= np.maximum(np.linalg.norm(ppmi, axis=1, keepdims=True), 1e-9)
    sim = ppmi @ ppmi.T
    np.fill_diagonal(sim, -np.inf)
    sim[:, df < min_df] = -np.inf
    top = np.argsort(-sim, axis=1)[:, :top_k]
    return np.where(np.take_along_axis(sim, top, axis=1) > 0, top, -1).astype(np.int32)


def substitute_queries(queries, neighbours, frac=0.2, seed=SEED):
    """Copy of ``queries`` with ``frac`` of each pantry swapped for a PMI neighbour.

    This stands in for "the user has cheddar, the recipe wants parmesan". It is a
    constructed variant, not observed behaviour; say so when reporting it.
    """
    rng = np.random.default_rng(seed)
    out = []
    for q in queries:
        pantry = list(q["pantry_ids"])
        k = max(1, int(round(frac * len(pantry))))
        for pos in rng.choice(len(pantry), size=min(k, len(pantry)), replace=False):
            options = [i for i in neighbours[pantry[pos]] if i >= 0 and i not in pantry]
            if options:
                pantry[pos] = int(rng.choice(options))
        out.append({"recipe_id": q["recipe_id"], "pantry_ids": pantry})
    return out


def core_set_groups(recipes):
    """One group id per recipe row; recipes with the same core ingredient set share it.

    Several recipes are the same list of ingredients under different names, so a
    retrieval hit must count any member of the true recipe's group.
    """
    seen, groups = {}, []
    for ids in recipes["core_ingredient_ids"]:
        key = frozenset(np.asarray(ids, dtype=int).tolist())
        groups.append(seen.setdefault(key, len(seen)))
    return np.asarray(groups, dtype=np.int32)
