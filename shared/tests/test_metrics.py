"""Unit tests for shared/metrics.py. Every expected value is worked out by hand.

Run from the repo root:  pytest shared/tests
"""

import math

import numpy as np
import pytest

from shared.metrics import (bootstrap_ci, bucket_users, hit_rate_at_k, mrr, mse, ndcg_at_k,
                            pairwise_accuracy, paired_bootstrap_ci, per_query_ndcg, r2,
                            rank_of_target, ranks_of_targets, recall_at_k,
                            set_precision_recall_at_k)


# --- rank_of_target --------------------------------------------------------

def test_rank_no_ties():
    # target score 0.7; only 0.9 is higher -> rank 2
    assert rank_of_target(np.array([0.1, 0.9, 0.7, 0.3]), target_idx=2) == 2


def test_rank_top():
    assert rank_of_target(np.array([0.5, 0.2, 0.1]), target_idx=0) == 1


def test_rank_excluded_items_ignored():
    # 0.9 and 0.8 are higher, but 0.9 is excluded -> rank 2
    assert rank_of_target(np.array([0.9, 0.8, 0.7, 0.1]), target_idx=2, exclude_idx=np.array([0])) == 2


def test_rank_target_never_excluded():
    assert rank_of_target(np.array([0.9, 0.5]), target_idx=1, exclude_idx=np.array([1])) == 2


def test_rank_ties_between_bounds():
    # 1 higher, 3 tied -> rank in 2..5
    scores = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1])
    ranks = {rank_of_target(scores, 1, rng=s) for s in range(200)}
    assert ranks <= {2, 3, 4, 5} and len(ranks) > 1


def test_rank_all_equal_is_average():
    # 9 others all tied: rank uniform on 1..10, mean 5.5
    scores = np.zeros(10)
    rng = np.random.default_rng(0)
    mean_rank = np.mean([rank_of_target(scores, 0, rng=rng) for _ in range(5000)])
    assert abs(mean_rank - 5.5) < 0.2


def test_rank_reproducible_with_seed():
    scores = np.zeros(50)
    assert rank_of_target(scores, 3, rng=258) == rank_of_target(scores, 3, rng=258)


# --- ranks_of_targets (vectorized) ------------------------------------------

def test_vectorized_matches_hand_values():
    scores = np.array([[0.1, 0.9, 0.7, 0.3],
                       [0.5, 0.2, 0.1, 0.0]])
    np.testing.assert_array_equal(ranks_of_targets(scores, np.array([2, 0])), [2, 1])


def test_vectorized_exclude_mask():
    scores = np.array([[0.9, 0.8, 0.7, 0.1]])
    mask = np.array([[True, False, False, False]])
    np.testing.assert_array_equal(ranks_of_targets(scores, np.array([2]), exclude_mask=mask), [2])


def test_vectorized_target_never_excluded():
    scores = np.array([[0.9, 0.5]])
    mask = np.array([[False, True]])
    np.testing.assert_array_equal(ranks_of_targets(scores, np.array([1]), exclude_mask=mask), [2])


def test_vectorized_ties_bounds():
    scores = np.tile(np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1]), (500, 1))
    r = ranks_of_targets(scores, np.full(500, 1), rng=1)
    assert r.min() >= 2 and r.max() <= 5 and len(set(r)) == 4


# --- hit rate, NDCG, MRR -----------------------------------------------------

RANKS = np.array([1, 3, 11, 2])


def test_hit_rate():
    assert hit_rate_at_k(RANKS, 10) == 0.75     # 3 of 4 within top 10
    assert hit_rate_at_k(RANKS, 1) == 0.25
    assert recall_at_k(RANKS, 10) == 0.75       # alias


def test_ndcg():
    # gains: 1/log2(2)=1, 1/log2(4)=0.5, 0 (rank 11 > 10), 1/log2(3)
    expected = (1 + 0.5 + 0 + 1 / math.log2(3)) / 4
    assert ndcg_at_k(RANKS, 10) == pytest.approx(expected)


def test_per_query_ndcg_mean_equals_ndcg():
    assert per_query_ndcg(RANKS, 10).mean() == pytest.approx(ndcg_at_k(RANKS, 10))


def test_mrr():
    assert mrr(RANKS) == pytest.approx((1 + 1 / 3 + 1 / 11 + 1 / 2) / 4)


# --- pairwise accuracy -------------------------------------------------------

def test_pairwise_one_negative():
    # win, loss, tie -> (1 + 0 + 0.5) / 3
    assert pairwise_accuracy([3, 1, 2], [1, 2, 2]) == pytest.approx(0.5)


def test_pairwise_several_negatives():
    # query 1: 2 vs [1, 3] -> 1 win of 2; query 2: 5 vs [5, 0] -> tie + win = 1.5 of 2
    assert pairwise_accuracy([2, 5], [[1, 3], [5, 0]]) == pytest.approx((1 + 1.5) / 4)


# --- set precision / recall --------------------------------------------------

def test_set_precision_recall():
    preds = [["a", "b", "c"], ["x", "y", "z"]]
    truth = [{"a", "c", "d"}, {"q"}]
    # query 1: top 2 = a, b -> 1 hit: precision 1/2, recall 1/3; query 2: 0 hits
    p, r = set_precision_recall_at_k(preds, truth, k=2)
    assert p == pytest.approx((0.5 + 0) / 2)
    assert r == pytest.approx((1 / 3 + 0) / 2)


def test_set_precision_recall_skips_empty_truth():
    p, r = set_precision_recall_at_k([["a"], ["b"]], [{"a"}, set()], k=1)
    assert (p, r) == (1.0, 1.0)


# --- regression ---------------------------------------------------------------

def test_mse():
    assert mse([1, 2, 3], [1, 2, 5]) == pytest.approx(4 / 3)


def test_r2():
    assert r2([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert r2([1, 2, 3], [2, 2, 2]) == pytest.approx(0.0)       # predicting the mean
    # SSE = 0.25*2, SST = 2 -> 1 - 0.5/2
    assert r2([1, 2, 3], [1.5, 2, 2.5]) == pytest.approx(0.75)


# --- bootstrap and buckets ----------------------------------------------------

def test_bootstrap_contains_mean_and_reproducible():
    values = np.random.default_rng(0).random(500)
    lo, hi = bootstrap_ci(values)
    assert lo < values.mean() < hi
    assert (lo, hi) == bootstrap_ci(values)


def test_bootstrap_constant():
    assert bootstrap_ci(np.ones(20)) == (1.0, 1.0)


def test_paired_bootstrap_detects_clear_difference():
    rng = np.random.default_rng(1)
    b = rng.random(400)
    lo, hi = paired_bootstrap_ci(b + 0.1, b)
    assert lo == pytest.approx(0.1) and hi == pytest.approx(0.1)


def test_bucket_users():
    labels = bucket_users(np.array([1, 2, 3, 4, 5, 6]))
    # cut points at the 1/3 and 2/3 quantiles: 2.67 and 4.33
    assert list(labels) == ["light", "light", "medium", "medium", "heavy", "heavy"]
