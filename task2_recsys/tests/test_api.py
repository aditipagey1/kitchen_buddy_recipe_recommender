"""API tests. They need the artifacts from `python -m task2_recsys.artifacts`; skipped otherwise."""

import time

import pytest

from task2_recsys.config import MODELS_DIR

pytestmark = pytest.mark.skipif(not (MODELS_DIR / "api_meta.json").exists(), reason="API artifacts not built")

LIKED = [456439, 237164]          # two eggplant parmesan recipes
KEYS = {"recipe_id", "name", "score", "shared_ingredients", "shared_tags"}


def test_returns_documented_format_and_never_the_liked_recipes():
    from task2_recsys.api import recommend_similar
    out = recommend_similar(LIKED, top_k=7)
    assert len(out) == 7
    assert all(set(r) == KEYS for r in out)
    assert all(isinstance(r["recipe_id"], int) and isinstance(r["score"], float) for r in out)
    assert not set(LIKED) & {r["recipe_id"] for r in out}
    assert [r["score"] for r in out] == sorted((r["score"] for r in out), reverse=True)


def test_exclude_ids_and_single_liked_recipe():
    from task2_recsys.api import recommend_similar
    top = recommend_similar([237164], top_k=5)
    banned = [top[0]["recipe_id"]]
    assert banned[0] not in {r["recipe_id"] for r in recommend_similar([237164], top_k=5, exclude_ids=banned)}


def test_unknown_or_empty_input_returns_empty_list_without_raising():
    from task2_recsys.api import recommend_similar
    assert recommend_similar([]) == [] and recommend_similar([1]) == [] and recommend_similar(LIKED, top_k=0) == []


def test_responds_in_under_two_seconds():
    from task2_recsys.api import recommend_similar
    t = time.time()
    recommend_similar(LIKED * 5, top_k=10)
    assert time.time() - t < 2.0


def test_recommendations_depend_on_what_was_liked():
    from task2_recsys.api import recommend_similar
    eggplant = {r["recipe_id"] for r in recommend_similar(LIKED, top_k=10)}
    cookies = {r["recipe_id"] for r in recommend_similar([120068, 248199], top_k=10)}
    assert len(eggplant & cookies) <= 3          # not the same popular list for everyone


def test_near_match_explanations_appear_and_name_the_liked_ingredient():
    from task2_recsys.api import _load, recommend_similar
    if not _load()["ing_near"]:
        import pytest as _p
        _p.skip("Word2Vec model not trained (python -m task2_recsys.w2v)")
    out = recommend_similar(LIKED, top_k=60)
    near = [t for r in out for t in r["shared_ingredients"] if "(like " in t]
    assert near, "expected some explanations to fall back to near matches"
    names = set(_load()["ing_names"])
    for text in near:
        shown, liked = text.split(" (like ", 1)
        assert shown in names and liked.rstrip(")") in names
