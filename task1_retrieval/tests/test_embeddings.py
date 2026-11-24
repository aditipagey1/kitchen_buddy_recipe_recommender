"""Tests for the soft similarity matrix and the soft_blend scores (toy inputs)."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from gensim.models import Word2Vec

from task1_retrieval.embeddings import _ShuffledLists, similarity_matrix
from task1_retrieval.retrieval import Pool, expand, score

NAMES = ["a", "b", "c", "d"]


def vectors():
    # "a" and "b" always appear together with "c", "d" is on its own.
    docs = [["a", "c"], ["b", "c"], ["a", "c"], ["b", "c"], ["d"]] * 20
    return Word2Vec(docs, vector_size=8, window=5, min_count=1, sg=1, epochs=5,
                    seed=258, workers=1).wv


def test_similarity_matrix_is_square_with_a_unit_diagonal():
    sim = similarity_matrix(vectors(), NAMES, tau=0.5)
    assert sim.shape == (4, 4)
    assert sim.diagonal().tolist() == [1.0, 1.0, 1.0, 1.0]


def test_similarities_below_tau_are_dropped():
    loose = similarity_matrix(vectors(), NAMES, tau=0.0)
    strict = similarity_matrix(vectors(), NAMES, tau=0.99)
    assert loose.nnz > strict.nnz
    assert strict.nnz == 4                                  # only the diagonal survives
    assert loose.min() >= 0.0                               # negative cosines never count


def test_gamma_squashes_the_neighbours_but_not_the_diagonal():
    one = similarity_matrix(vectors(), NAMES, tau=0.3, gamma=1).toarray()
    two = similarity_matrix(vectors(), NAMES, tau=0.3, gamma=2).toarray()
    off = (one < 1.0) & (one > 0.0)
    assert np.all(two[off] < one[off])
    assert two.diagonal().tolist() == [1.0] * 4


def test_an_ingredient_with_no_vector_falls_back_to_exact_matching():
    sim = similarity_matrix(vectors(), NAMES + ["unseen"], tau=0.5)
    assert sim[4].toarray().ravel().tolist() == [0, 0, 0, 0, 1]


def test_expand_spreads_a_pantry_item_onto_its_neighbours():
    sim = sp.csr_matrix(np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    assert expand([[0]], 3, sim)[:, 0] == pytest.approx([1.0, 0.8, 0.0])
    assert expand([[0, 2]], 3, sim)[:, 0] == pytest.approx([1.0, 0.8, 1.0])


def test_soft_blend_equals_exact_blend_when_matching_is_exact():
    # Identity similarity and a flat document frequency make the idf weights
    # constant, so soft coverage collapses to |P n R| / |R|.
    recipes = pd.DataFrame({"recipe_id": [10, 11, 12],
                            "core_ingredient_ids": [[0, 1, 2], [0, 1], [2, 3, 4]]})
    pool = Pool(recipes, [1, 1, 1, 1, 1])
    q = expand([[0, 1, 3]], pool.vocab_size, sp.identity(5, format="csr"))
    soft = score(pool, q, [3], "soft_blend", lam=0.5)
    exact = score(pool, expand([[0, 1, 3]], pool.vocab_size), [3], "exact_blend", lam=0.5)
    assert soft.ravel() == pytest.approx(exact.ravel(), abs=1e-6)


def test_soft_coverage_charges_more_for_a_rare_missing_ingredient():
    # Both recipes hold pantry item 1 and miss one ingredient: recipe 10 misses
    # the rare ingredient 2, recipe 11 misses the common ingredient 3.
    recipes = pd.DataFrame({"recipe_id": range(100),
                            "core_ingredient_ids": [[1, 2], [1, 3]] + [[0]] * 98})
    pool = Pool(recipes, [50, 10, 2, 40])
    q = expand([[1]], pool.vocab_size, sp.identity(4, format="csr"))
    s = score(pool, q, [1], "soft_blend", lam=1.0).ravel()
    assert s[1] > s[0]


def test_an_ingredient_in_almost_every_recipe_gets_no_idf_weight():
    recipes = pd.DataFrame({"recipe_id": [10, 11], "core_ingredient_ids": [[0, 1], [0, 1]]})
    assert Pool(recipes, [2, 1]).idf.tolist() == [0.0, 0.0]


def test_shuffled_lists_reorders_on_every_pass():
    docs = [list(range(12))]
    corpus = _ShuffledLists(docs, seed=258)
    first, second = list(corpus)[0], list(corpus)[0]
    assert sorted(first) == sorted(second) == list(range(12))
    assert first != second
