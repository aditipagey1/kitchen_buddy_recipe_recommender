"""Tests for the Task 1 scoring functions (hand-computed on a 4-recipe pool)."""

import numpy as np
import pandas as pd
import pytest

from task1_retrieval.retrieval import Pool, expand, score, top_k

FREQ = [2, 2, 2, 1, 1]          # document frequency per ingredient id


def pool():
    recipes = pd.DataFrame({
        "recipe_id": [10, 11, 12, 13],
        "core_ingredient_ids": [[0, 1, 2], [0, 1], [2, 3, 4], []],
    })
    return Pool(recipes, FREQ)


def scores_for(pantry, model="jaccard", lam=0.5):
    p = pool()
    q = expand([pantry], p.vocab_size)
    return score(p, q, [len(pantry)], model, lam)[:, 0]


def test_jaccard_matches_the_hand_computed_values():
    # pantry {0, 1}: recipe 10 shares 2 of 3, recipe 11 is an exact match.
    assert scores_for([0, 1]) == pytest.approx([2 / 3, 1.0, 0.0, 0.0])


def test_jaccard_is_one_only_for_an_exact_set_match():
    assert scores_for([0, 1, 2])[0] == pytest.approx(1.0)
    assert scores_for([0, 1, 2])[1] == pytest.approx(2 / 3)


def test_an_empty_recipe_scores_zero_instead_of_dividing_by_zero():
    assert scores_for([0, 1])[3] == 0.0


def test_expand_marks_the_pantry_and_nothing_else():
    q = expand([[0, 2], [4]], 5)
    assert q.shape == (5, 2)
    assert q[:, 0].tolist() == [1, 0, 1, 0, 0]
    assert q[:, 1].tolist() == [0, 0, 0, 0, 1]


def test_idf_is_higher_for_rarer_ingredients():
    p = pool()
    assert p.idf[3] > p.idf[0]
    assert p.row_len.tolist() == [3, 2, 3, 0]


def test_top_k_returns_the_best_recipes_first():
    s = np.array([[0.1], [0.9], [0.5], [0.0]])
    assert top_k(s, 3)[:, 0].tolist() == [1, 2, 0]


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError):
        scores_for([0, 1], model="magic")


def test_exact_blend_matches_the_hand_computed_coverage_and_usage():
    # pantry {0, 1, 3}: recipe 10 covers 2 of 3 and uses 2 of 3; recipe 11 covers
    # 2 of 2 and uses 2 of 3.
    s = scores_for([0, 1, 3], model="exact_blend", lam=0.5)
    assert s[0] == pytest.approx(0.5 * (2 / 3) + 0.5 * (2 / 3))
    assert s[1] == pytest.approx(0.5 * 1.0 + 0.5 * (2 / 3))


def test_lambda_one_is_coverage_only_and_lambda_zero_is_usage_only():
    assert scores_for([0, 1, 3], "exact_blend", lam=1.0)[1] == pytest.approx(1.0)
    assert scores_for([0, 1, 3], "exact_blend", lam=0.0)[1] == pytest.approx(2 / 3)


def test_usage_stops_a_short_recipe_from_winning_on_coverage_alone():
    # recipe 11 (2 ingredients) is fully covered, but recipe 10 uses more of a
    # pantry that holds all of recipe 10.
    s = scores_for([0, 1, 2], "exact_blend", lam=0.3)
    assert s[0] > s[1]
