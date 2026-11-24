"""Ranking and tuning for Task 1.

Every query is one recipe whose pantry we kept part of, so the metric is: where
does the true recipe come back in the ranking of all 481,536 recipes? Recipes
that share the true recipe's core ingredient set are the same answer under a
different name, so they are excluded from the ranking rather than counted as
better hits.

    ranks = rank_queries(pool, queries, "exact_blend", lams=[0.5])[0.5]
    best, grid = tune_lambda(pool, val_queries, "exact_blend")

``evaluate_all`` runs the whole Task 1 evaluation and logs every number to
results/results.jsonl, which is also what ``python -m task1_retrieval.evaluate``
does from the command line.
"""

import numpy as np

from data_pipeline.paths import SEED
from shared.metrics import bootstrap_ci, mrr, ranks_of_targets, recall_at_k
from shared.results import log_result
from task1_retrieval.retrieval import combine, expand, score_parts

BATCH = 64          # queries scored at once: 64 x 481,536 floats is about 250 MB
LAMBDAS = (0.3, 0.5, 0.7, 0.9)
MODELS = ("jaccard", "exact_blend", "soft_blend")
KS = (1, 5, 10, 50)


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


def query_sets(recipes, vocab, split="test", n=5000, seed=SEED):
    """The four Task 1 query settings, all drawn from the same recipes.

    ``masked_0.5_noise5`` and ``substitute_variant`` are the ``masked_0.5``
    pantries with noise added or items swapped, so the settings differ only in
    the stated way.
    """
    from task1_retrieval.queries import (make_pantry_queries, pmi_neighbours, split_ids,
                                         substitute_queries)

    ids = split_ids(split)
    masked_05 = make_pantry_queries(recipes, ids, 0.5, seed, n=n)
    neighbours = pmi_neighbours(recipes, split_ids("train"), len(vocab["freq"]))
    return {
        "masked_0.3": make_pantry_queries(recipes, ids, 0.3, seed, n=n),
        "masked_0.5": masked_05,
        "masked_0.5_noise5": make_pantry_queries(recipes, ids, 0.5, seed, noise=5, n=n,
                                                 freq=vocab["freq"]),
        "substitute_variant": substitute_queries(masked_05, neighbours, 0.2, seed),
    }


def log_ranks(experiment, model, ranks, extra=None):
    """Log recall@1/5/10/50 and MRR for one (experiment, model), with bootstrap CIs."""
    for k in KS:
        hits = np.asarray(ranks) <= k
        log_result("task1", experiment, model, f"recall@{k}", recall_at_k(ranks, k),
                   ci=bootstrap_ci(hits), n=len(ranks), seed=SEED, extra=extra)
    reciprocal = 1.0 / np.asarray(ranks, dtype=float)
    log_result("task1", experiment, model, "mrr", mrr(ranks), ci=bootstrap_ci(reciprocal),
               n=len(ranks), seed=SEED, extra=extra)


def evaluate_all(sets, pool, lambdas, sim=None, log=True, verbose=True):
    """Rank every query set with every model; returns ``{(experiment, model): ranks}``.

    lambdas: ``{model: lam}``, as tuned on the validation queries
    sim:     the soft similarity matrix, used by ``soft_blend`` only
    log:     append every metric to results/results.jsonl
    """
    out = {}
    for experiment, queries in sets.items():
        for model in MODELS:
            lam = lambdas.get(model, 0.5)
            ranks = rank_queries(pool, queries, model, lams=[lam],
                                 sim=sim if model == "soft_blend" else None)[lam]
            out[(experiment, model)] = ranks
            if log:
                log_ranks(experiment, model, ranks, extra={"lambda": lam})
            if verbose:
                print(f"  {experiment:20s} {model:12s} recall@10 {recall_at_k(ranks, 10):.4f}"
                      f"  mrr {mrr(ranks):.4f}", flush=True)
    return out


def main():
    from shared.io import load_recipes, load_vocab
    from task1_retrieval.embeddings import load_soft_model
    from task1_retrieval.queries import make_pantry_queries, split_ids
    from task1_retrieval.retrieval import Pool

    recipes, vocab = load_recipes(), load_vocab("ingredient")
    pool = Pool(recipes, vocab["freq"])
    val = make_pantry_queries(recipes, split_ids("val"), 0.5, SEED, n=2000)
    print("tuning exact_blend on 2,000 masked_0.5 validation queries")
    lam_exact, _ = tune_lambda(pool, val, "exact_blend")
    sim, config = load_soft_model()
    lambdas = {"exact_blend": lam_exact, "soft_blend": config["lambda"]}
    print(f"evaluating on 5,000 test queries per setting (soft_blend: {config})")
    evaluate_all(query_sets(recipes, vocab), pool, lambdas, sim=sim)


if __name__ == "__main__":
    main()
