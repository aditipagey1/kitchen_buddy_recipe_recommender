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

from task1_retrieval.queries import binary_matrix


class Pool:
    """All recipes as a sparse ingredient matrix, with the idf weights alongside.

    recipes: recipes table (needs recipe_id, core_ingredient_ids)
    freq:    document frequency per ingredient id (``ingredient_vocab.json``)
    """

    def __init__(self, recipes, freq):
        df = np.asarray(freq, dtype=np.float32)
        self.vocab_size = len(df)
        self.recipe_ids = recipes["recipe_id"].to_numpy()
        self.R = binary_matrix(recipes["core_ingredient_ids"], self.vocab_size)
        self.idf = np.log(len(self.recipe_ids) / (1.0 + df)).astype(np.float32)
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


def score(pool, q, pantry_sizes, model, lam=0.5):
    """``(n_recipes, n_queries)`` scores for one of the three Task 1 models.

    pantry_sizes: |P| per query (the number of ingredients in each pantry)
    lam:          blend weight on coverage, ignored by ``jaccard``
    """
    inter = pool.R @ q                                   # |P n R|, or its soft version
    sizes = np.asarray(pantry_sizes, dtype=np.float32)[None, :]
    if model == "jaccard":
        union = pool.row_len[:, None] + sizes - inter
        return inter / np.maximum(union, 1e-9)
    raise ValueError(f"score: unknown model {model!r}")


def top_k(scores, k):
    """``(k, n_queries)`` recipe row indices, best first."""
    k = min(k, scores.shape[0])
    part = np.argpartition(-scores, k - 1, axis=0)[:k]
    order = np.take_along_axis(scores, part, axis=0).argsort(axis=0)[::-1]
    return np.take_along_axis(part, order, axis=0)
