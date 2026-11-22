"""
Shared evaluation metrics for Kitchen Buddy (owner: Aditya).

Every task imports its metrics from here so that the same name always means
the same calculation. Keep the function signatures stable: if one needs to
change, tell the team first.

Ranking metrics work on RANKS: the 1-based position of the true item among the
candidates (1 = ranked first). Compute ranks with `rank_of_target` (one query)
or `ranks_of_targets` (many queries at once), then pass the array of ranks to
`hit_rate_at_k`, `ndcg_at_k` or `mrr`.

    from shared.metrics import ranks_of_targets, hit_rate_at_k, ndcg_at_k, bootstrap_ci
    ranks = ranks_of_targets(score_matrix, target_idx)          # one row per user
    hr = hit_rate_at_k(ranks, 10)
    lo, hi = bootstrap_ci(ranks <= 10)                           # 95% CI for HR@10
"""

import numpy as np

DEFAULT_SEED = 258


def _rng(rng):
    """Accept None, an int seed, or a numpy Generator."""
    if rng is None:
        return np.random.default_rng(DEFAULT_SEED)
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


# ---------------------------------------------------------------------------
# Ranks
# ---------------------------------------------------------------------------

def rank_of_target(scores: np.ndarray, target_idx: int,
                   exclude_idx: np.ndarray | None = None, rng=None) -> int:
    """1-based rank of the target among the candidates.

    rank = 1 + (number of candidates with a strictly higher score)
             + a random share of the candidates with exactly the same score.
    Excluded candidates (e.g. items the user already has in training) are
    ignored, and so is the target itself. Breaking ties randomly means a model
    that gives every item the same score gets an average rank, not rank 1.

    scores:      1-D array, one score per candidate
    target_idx:  index of the true item in `scores`
    exclude_idx: indices to ignore (the target is never excluded)
    rng:         None, an int seed, or a numpy Generator (for tie breaking)
    """
    scores = np.asarray(scores, dtype=float)
    keep = np.ones(len(scores), dtype=bool)
    if exclude_idx is not None and len(exclude_idx) > 0:
        keep[np.asarray(exclude_idx, dtype=int)] = False
    keep[target_idx] = False
    others = scores[keep]
    t = scores[target_idx]
    higher = int(np.sum(others > t))
    ties = int(np.sum(others == t))
    return 1 + higher + (int(_rng(rng).integers(0, ties + 1)) if ties else 0)


def ranks_of_targets(scores: np.ndarray, target_idx: np.ndarray,
                     exclude_mask: np.ndarray | None = None, rng=None) -> np.ndarray:
    """Vectorized `rank_of_target` for many queries at once.

    scores:       2-D array (n_queries, n_candidates)
    target_idx:   1-D array (n_queries,), the true item's column in each row
    exclude_mask: optional boolean array like `scores`; True = ignore that candidate
                  (the target is never excluded, even if marked)
    Returns a 1-D int array of 1-based ranks. Process users in batches if the
    full matrix does not fit in memory.
    """
    scores = np.asarray(scores, dtype=float)
    target_idx = np.asarray(target_idx, dtype=int)
    rows = np.arange(len(scores))
    t = scores[rows, target_idx][:, None]
    keep = np.ones(scores.shape, dtype=bool) if exclude_mask is None else ~np.asarray(exclude_mask, dtype=bool)
    keep[rows, target_idx] = False
    higher = ((scores > t) & keep).sum(axis=1)
    ties = ((scores == t) & keep).sum(axis=1)
    share = np.floor(_rng(rng).random(len(scores)) * (ties + 1)).astype(int)   # uniform in 0..ties
    return 1 + higher + share


# ---------------------------------------------------------------------------
# Ranking metrics (inputs: array of 1-based ranks)
# ---------------------------------------------------------------------------

def hit_rate_at_k(ranks: np.ndarray, k: int) -> float:
    """Share of queries whose true item is in the top k."""
    return float(np.mean(np.asarray(ranks) <= k))


# With one held-out item per query, Recall@k is the same as hit rate.
recall_at_k = hit_rate_at_k


def ndcg_at_k(ranks: np.ndarray, k: int) -> float:
    """Mean of 1 / log2(rank + 1) for ranks <= k, else 0.
    With a single relevant item the ideal DCG is 1, so no normalizing is needed."""
    ranks = np.asarray(ranks, dtype=float)
    gains = np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)
    return float(np.mean(gains))


def mrr(ranks: np.ndarray) -> float:
    """Mean reciprocal rank: mean of 1 / rank."""
    return float(np.mean(1.0 / np.asarray(ranks, dtype=float)))


def pairwise_accuracy(pos_scores, neg_scores) -> float:
    """Probability that a true item scores higher than a negative; ties count 0.5.

    pos_scores: (n,) one score per query
    neg_scores: (n,) one negative per query, or (n, m) m negatives per query
    """
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    if neg.ndim == pos.ndim + 1:
        pos = pos[:, None]
    return float(np.mean((pos > neg) + 0.5 * (pos == neg)))


def set_precision_recall_at_k(pred_lists, true_sets, k) -> tuple[float, float]:
    """Precision@k and recall@k when a query can have several correct answers.

    pred_lists: list of ranked prediction lists (best first)
    true_sets:  list of sets of correct answers
    Precision = |top k ∩ true| / k; recall = |top k ∩ true| / |true|.
    Queries with no correct answers are skipped.
    """
    precisions, recalls = [], []
    for preds, truth in zip(pred_lists, true_sets):
        truth = set(truth)
        if not truth:
            continue
        hits = len(set(list(preds)[:k]) & truth)
        precisions.append(hits / k)
        recalls.append(hits / len(truth))
    if not precisions:
        return 0.0, 0.0
    return float(np.mean(precisions)), float(np.mean(recalls))


# ---------------------------------------------------------------------------
# Regression metrics
# ---------------------------------------------------------------------------

def mse(y_true, y_pred) -> float:
    """Mean squared error."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


def r2(y_true, y_pred) -> float:
    """Coefficient of determination: 1 - SSE / SST (0 = no better than predicting the mean)."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    sst = np.sum((y_true - y_true.mean()) ** 2)
    if sst == 0:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / sst)


# ---------------------------------------------------------------------------
# Reliability: confidence intervals and user groups
# ---------------------------------------------------------------------------

def bootstrap_ci(values, stat=np.mean, n_boot=1000, alpha=0.05, seed=DEFAULT_SEED) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for `stat(values)`.

    values: one number per user or query, e.g. (ranks <= 10) for HR@10,
            or the per-query NDCG gains. Resampled with replacement n_boot times.
    Returns (lower, upper) for a (1 - alpha) interval, 95% by default.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    stats = np.array([stat(values[rng.integers(0, n, n)]) for _ in range(n_boot)])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def paired_bootstrap_ci(values_a, values_b, stat=np.mean, n_boot=1000, alpha=0.05,
                        seed=DEFAULT_SEED) -> tuple[float, float]:
    """Confidence interval for stat(a) - stat(b), resampling the SAME queries for both models.

    Use this to compare two models evaluated on the same queries (e.g. model vs
    baseline). If the interval does not contain 0, the difference is unlikely
    to be luck.
    """
    a, b = np.asarray(values_a, dtype=float), np.asarray(values_b, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(stat(a[idx]) - stat(b[idx]))
    diffs = np.array(diffs)
    return float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))


def per_query_ndcg(ranks: np.ndarray, k: int) -> np.ndarray:
    """NDCG@k for each query separately (what to pass to bootstrap_ci)."""
    ranks = np.asarray(ranks, dtype=float)
    return np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)


def bucket_users(train_counts: np.ndarray, quantiles=(1 / 3, 2 / 3)) -> np.ndarray:
    """Label each user "light", "medium" or "heavy" by their number of training interactions.

    Cut points are the given quantiles of train_counts. Users exactly on a cut
    point go to the lower group.
    """
    counts = np.asarray(train_counts, dtype=float)
    lo, hi = np.quantile(counts, quantiles)
    return np.where(counts <= lo, "light", np.where(counts <= hi, "medium", "heavy"))
