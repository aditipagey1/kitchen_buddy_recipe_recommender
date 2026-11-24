"""Tests for the Task 1 pantry query sets (toy inputs only, no data files)."""

import numpy as np
import pandas as pd

from task1_retrieval.queries import (binary_matrix, core_set_groups, make_pantry_queries,
                                     pmi_neighbours, substitute_queries)

VOCAB = 10


def toy():
    return pd.DataFrame({
        "recipe_id": [1, 2, 3, 4],
        "core_ingredient_ids": [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 6, 7], [0, 1],
                                [0, 1, 2, 3, 4, 5]],
        "ingredient_ids": [[0, 1, 2, 3, 4, 5, 8], [0, 1, 2, 3, 4, 5, 6, 7], [0, 1],
                           [0, 1, 2, 3, 4, 5]],
    })


ALL = {1, 2, 3, 4}


def test_eligibility_needs_min_core_and_membership():
    qs = make_pantry_queries(toy(), ALL, 0.5, 258)
    assert sorted(q["recipe_id"] for q in qs) == [1, 2, 4]      # recipe 3 has 2 core ids
    assert [q["recipe_id"] for q in make_pantry_queries(toy(), {2}, 0.5, 258)] == [2]


def test_pantry_size_follows_mask_frac():
    sizes = {q["recipe_id"]: len(q["pantry_ids"]) for q in make_pantry_queries(toy(), ALL, 0.5, 258)}
    assert sizes == {1: 3, 2: 4, 4: 3}


def test_pantry_never_drops_below_three():
    qs = make_pantry_queries(toy(), {1}, 0.9, 258)
    assert len(qs[0]["pantry_ids"]) == 3


def test_pantry_is_a_subset_of_the_core_ingredients():
    core = dict(zip(toy()["recipe_id"], toy()["core_ingredient_ids"]))
    for q in make_pantry_queries(toy(), ALL, 0.5, 258):
        assert set(q["pantry_ids"]) <= set(core[q["recipe_id"]])


def test_same_seed_gives_the_same_queries():
    a = make_pantry_queries(toy(), ALL, 0.5, 258)
    b = make_pantry_queries(toy(), ALL, 0.5, 258)
    c = make_pantry_queries(toy(), ALL, 0.5, 7)
    assert a == b and a != c


def test_noise_pads_with_ingredients_the_recipe_does_not_use():
    freq = np.arange(VOCAB, 0, -1)
    used = dict(zip(toy()["recipe_id"], toy()["ingredient_ids"]))
    for q in make_pantry_queries(toy(), ALL, 0.5, 258, noise=2, freq=freq):
        pantry = q["pantry_ids"]
        assert len(pantry) == len(set(pantry))
        assert len(set(pantry) - set(used[q["recipe_id"]])) == 2


def test_n_caps_the_number_of_queries():
    assert len(make_pantry_queries(toy(), ALL, 0.5, 258, n=2)) == 2


def test_substitute_queries_swaps_at_least_one_item():
    neighbours = np.full((VOCAB, 2), -1, dtype=np.int32)
    neighbours[:, 0] = 9                                        # 9 is in no toy recipe
    qs = make_pantry_queries(toy(), ALL, 0.5, 258)
    subs = substitute_queries(qs, neighbours, frac=0.2, seed=258)
    for before, after in zip(qs, subs):
        assert len(after["pantry_ids"]) == len(before["pantry_ids"])
        assert 9 in after["pantry_ids"]
    assert subs == substitute_queries(qs, neighbours, frac=0.2, seed=258)


def test_core_set_groups_shares_an_id_for_identical_core_sets():
    groups = core_set_groups(toy())
    assert groups[0] == groups[3]                               # recipes 1 and 4 match
    assert len(set(groups.tolist())) == 3


def test_binary_matrix_marks_exactly_the_listed_ingredients():
    R = binary_matrix(toy()["core_ingredient_ids"], VOCAB)
    assert R.shape == (4, VOCAB)
    assert R[2].toarray().tolist() == [[1, 1, 0, 0, 0, 0, 0, 0, 0, 0]]


def test_pmi_neighbours_finds_ingredients_used_in_the_same_context():
    # 1 and 2 never appear together, but both are cooked with 0: substitutes.
    recipes = pd.DataFrame({
        "recipe_id": [1, 2, 3, 4],
        "core_ingredient_ids": [[0, 1], [0, 1], [0, 2], [0, 2]],
    })
    neighbours = pmi_neighbours(recipes, {1, 2, 3, 4}, VOCAB, top_k=1, min_df=1)
    assert neighbours.shape == (VOCAB, 1)
    assert neighbours[1, 0] == 2 and neighbours[2, 0] == 1
    assert neighbours[9, 0] == -1                               # unseen ingredient, no neighbour


def test_pmi_neighbours_skips_ingredients_that_are_too_rare():
    recipes = pd.DataFrame({
        "recipe_id": [1, 2, 3, 4],
        "core_ingredient_ids": [[0, 1], [0, 1], [0, 2], [0, 2]],
    })
    assert pmi_neighbours(recipes, {1, 2, 3, 4}, VOCAB, top_k=1, min_df=3)[1, 0] == -1
