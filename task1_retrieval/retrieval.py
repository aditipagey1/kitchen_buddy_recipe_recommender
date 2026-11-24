"""Task 1 retrieval: score every recipe against a pantry.

The pool is **all** recipes (the split only decides which recipes become
queries), held as one sparse recipes-by-ingredient matrix. Scoring a batch of
pantries is then a single sparse matmul, so 5,000 queries over 481,536 recipes
take a few seconds.

    pool = Pool(recipes, vocab["freq"])
    q = expand([q["pantry_ids"] for q in queries], pool.vocab_size)
    scores = score(pool, q, sizes, "jaccard")          # (n_recipes, n_queries)
"""

import numpy as np

from task1_retrieval.queries import binary_matrix, core_set_groups


class Pool:
    """All recipes as a sparse ingredient matrix, with the idf weights alongside.

    recipes: recipes table (needs recipe_id, core_ingredient_ids)
    freq:    document frequency per ingredient id (``ingredient_vocab.json``)
    """

    def __init__(self, recipes, freq):
        df = np.asarray(freq, dtype=np.float32)
        self.vocab_size = len(df)
        self.recipe_ids = recipes["recipe_id"].to_numpy()
        self.row_of = {int(r): i for i, r in enumerate(self.recipe_ids)}
        self.groups = core_set_groups(recipes)                           # duplicate core sets
        self.R = binary_matrix(recipes["core_ingredient_ids"], self.vocab_size)
        # Clipped at 0: an ingredient in nearly every recipe says nothing about it,
        # and a negative weight would invert the ranking.
        self.idf = np.maximum(np.log(len(self.recipe_ids) / (1.0 + df)), 0.0).astype(np.float32)
        self.R_idf = self.R.multiply(self.idf).tocsr()
        self.row_len = np.asarray(self.R.sum(axis=1)).ravel()            # |R|
        self.row_idf = np.asarray(self.R_idf.sum(axis=1)).ravel()        # sum of idf over R


def expand(pantries, vocab_size, sim=None):
    """``(vocab_size, n_pantries)`` query block, one column per pantry.

    With ``sim=None`` a column is the pantry's indicator vector. With a sparse
    similarity matrix it is ``q[v] = max over pantry items p of sim(p, v)``, so a
    pantry item also speaks, more quietly, for its near neighbours.
    """
    q = np.zeros((vocab_size, len(pantries)), dtype=np.float32)
    for j, ids in enumerate(pantries):
        if sim is None:
            q[ids, j] = 1.0
        elif len(ids):
            q[:, j] = sim[ids].max(axis=0).toarray().ravel()
    return q


def score_parts(pool, q):
    """The two sparse matmuls every model is built from: the plain overlap between
    pantry and recipe, and the same overlap weighted by ingredient idf."""
    return pool.R @ q, pool.R_idf @ q


def combine(pool, parts, pantry_sizes, model, lam=0.5):
    """``(n_recipes, n_queries)`` scores from precomputed parts.

    Reusing the parts is what makes tuning cheap: one matmul serves a whole
    lambda grid.

    * ``jaccard``     - overlap / union, the baseline
    * ``soft_blend``  - the same blend over soft matches, with coverage weighted
      by ingredient idf: missing saffron costs more than missing onion. Usage is
      ``min(1, sum of matched pantry mass / |P|)``; the guide writes it as a max
      over the recipe's ingredients per pantry item, which is not a matmul. The
      two agree exactly when matching is exact, and on 1,000 validation queries
      the guide's version (computed exactly, by re-ranking the top 200) scored
      the same or lower, so nothing is lost by taking the cheap form.
    * ``exact_blend`` - ``lam * coverage + (1 - lam) * usage``, where
      ``coverage = |P n R| / |R|`` (how much of the recipe you can make) and
      ``usage = |P n R| / |P|`` (how much of your pantry it uses). Short recipes
      make coverage trivially high, so usage is what stops a two-ingredient
      recipe from winning every query.

    pantry_sizes: |P| per query
    lam:          blend weight on coverage, ignored by ``jaccard``
    """
    inter = parts[0]
    sizes = np.maximum(np.asarray(pantry_sizes, dtype=np.float32), 1.0)[None, :]
    if model == "jaccard":
        return inter / np.maximum(pool.row_len[:, None] + sizes - inter, 1e-9)
    if model == "exact_blend":
        coverage = inter / np.maximum(pool.row_len, 1.0)[:, None]
    elif model == "soft_blend":
        coverage = parts[1] / np.maximum(pool.row_idf, 1e-9)[:, None]
    else:
        raise ValueError(f"combine: unknown model {model!r}")
    usage = np.minimum(1.0, inter / sizes)
    return lam * coverage + (1.0 - lam) * usage


def score(pool, q, pantry_sizes, model, lam=0.5):
    """Scores for one query block in one call (tuning uses the two parts above)."""
    return combine(pool, score_parts(pool, q), pantry_sizes, model, lam)


def top_k(scores, k):
    """``(k, n_queries)`` recipe row indices, best first."""
    k = min(k, scores.shape[0])
    part = np.argpartition(-scores, k - 1, axis=0)[:k]
    order = np.take_along_axis(scores, part, axis=0).argsort(axis=0)[::-1]
    return np.take_along_axis(part, order, axis=0)


def explain(pool, pantry_ids, row, names, sim=None):
    """``(matched, missing)`` ingredient names for one recipe against one pantry.

    A soft match reads like ``"cheddar cheese (for parmesan cheese)"``: the recipe
    wants the second, the pantry offers the first. ``missing`` is what nothing in
    the pantry speaks for.
    """
    core = pool.R.indices[pool.R.indptr[row]:pool.R.indptr[row + 1]]
    pantry = {int(i) for i in pantry_ids}
    matched, missing = [], []
    for ingredient in (int(i) for i in core):
        if ingredient in pantry:
            matched.append(names[ingredient])
            continue
        best, strength = None, 0.0
        for item in pantry if sim is not None else ():
            if sim[item, ingredient] > strength:
                best, strength = item, sim[item, ingredient]
        if best is None:
            missing.append(names[ingredient])
        else:
            matched.append(f"{names[best]} (for {names[ingredient]})")
    return matched, missing
