"""Tests for the demo API. Skipped unless the processed data and models/task1 exist."""

import pytest

from data_pipeline.paths import PROCESSED_DIR
from task1_retrieval.embeddings import CONFIG_PATH

pytestmark = pytest.mark.skipif(
    not (CONFIG_PATH.exists() and (PROCESSED_DIR / "recipes.parquet").exists()),
    reason="needs data/processed and models/task1 (see docs/Shivam.md)")

PANTRY = ["Chicken Breasts", "rice", "soy sauce", "garlic", "fresh ginger"]


def test_returns_the_requested_number_of_well_formed_recipes():
    results = recommend()
    assert len(results) == 5
    assert all(set(r) == {"recipe_id", "name", "score", "coverage", "matched", "missing"}
               for r in results)
    assert [r["score"] for r in results] == sorted((r["score"] for r in results), reverse=True)
    assert all(0.0 <= r["coverage"] <= 1.0 for r in results)


def test_matched_and_missing_cover_the_recipe():
    from task1_retrieval.api import warm_up
    pool = warm_up()["pool"]
    for r in recommend():
        row = pool.row_of[r["recipe_id"]]
        assert len(r["matched"]) + len(r["missing"]) == pool.row_len[row]


def test_unknown_ingredients_are_ignored_and_an_empty_pantry_returns_nothing():
    from task1_retrieval.api import recommend_from_pantry
    assert recommend_from_pantry(PANTRY + ["blorf", "unicorn tears"], top_k=5) == recommend()
    assert recommend_from_pantry([], top_k=5) == []
    assert recommend_from_pantry(["blorf"], top_k=5) == []
    assert recommend_from_pantry(PANTRY, top_k=0) == []


def recommend():
    from task1_retrieval.api import recommend_from_pantry
    return recommend_from_pantry(PANTRY, top_k=5)
