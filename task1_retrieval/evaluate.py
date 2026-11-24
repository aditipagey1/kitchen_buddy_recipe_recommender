"""Ranking and tuning for Task 1.

Every query is one recipe whose pantry we kept part of, so the metric is: where
does the true recipe come back in the ranking of all 481,536 recipes? Recipes
that share the true recipe's core ingredient set are the same answer under a
different name, so they are excluded from the ranking rather than counted as
better hits.

    ranks = rank_queries(pool, queries, "exact_blend", lams=[0.5])[0.5]
    best, grid = tune_lambda(pool, val_queries, "exact_blend")
"""

import numpy as np

from data_pipeline.paths import SEED
from shared.metrics import ranks_of_targets, recall_at_k
from task1_retrieval.retrieval import combine, expand, score_parts

BATCH = 64          # queries scored at once: 64 x 481,536 floats is about 250 MB
LAMBDAS = (0.3, 0.5, 0.7, 0.9)


def rank_queries(pool, queries, model, lams=(0.5,), sim=None, batch=BATCH, seed=SEED):
    """``{lam: 1-based ranks}`` for every query. One matmul serves the whole grid."""
    out = {lam: [] for lam in lams}
    for start in range(0, len(queries), batch):
        chunk = queries[start:start + batch]
        pantries = [q["pantry_ids"] for q in chunk]
        sizes = [len(p) for p in pantries]
        rows = np.array([pool.row_of[q["recipe_id"]] for q in chunk])
        duplicates = pool.groups[None, :] == pool.groups[rows][:, None]
        parts = score_parts(pool, expand(pantries, pool.vocab_size, sim))
        for lam in lams:
            scores = combine(pool, parts, sizes, model, lam)
            out[lam].append(ranks_of_targets(scores.T, rows, exclude_mask=duplicates, rng=seed))
    return {lam: np.concatenate(chunks) for lam, chunks in out.items()}


def tune_lambda(pool, queries, model, lams=LAMBDAS, sim=None, k=10, verbose=True):
    """Pick the blend weight with the best recall@k on the validation queries."""
    grid = {lam: recall_at_k(ranks, k) for lam, ranks
            in rank_queries(pool, queries, model, lams=lams, sim=sim).items()}
    best = max(grid, key=grid.get)
    if verbose:
        for lam, value in grid.items():
            print(f"  lambda {lam}: recall@{k} {value:.4f}" + ("   <- chosen" if lam == best else ""))
    return best, grid
