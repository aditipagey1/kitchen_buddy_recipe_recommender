"""Tests for the shared ingredient normalizer."""

import pytest

from shared.text import normalize_ingredient

CASES = [
    # prep and size words come off
    ("Fresh Chopped Tomatoes", "tomato"),
    ("finely minced garlic", "garlic"),
    ("extra-large eggs", "egg"),
    ("boneless skinless chicken breasts", "chicken breast"),
    ("fresh ground black pepper", "black pepper"),
    ("frozen chopped spinach", "spinach"),
    ("shredded sharp cheddar cheese", "sharp cheddar cheese"),
    # quantities, units and punctuation come off
    ("1 cup of sugar", "sugar"),
    ("2 tablespoons olive oil", "olive oil"),
    ("butter (softened)", "butter"),
    ("2% low-fat milk", "low fat milk"),
    ("a pinch of salt", "salt"),
    # a unit word survives when it is the whole ingredient
    ("cloves", "clove"),
    ("fresh garlic cloves", "garlic"),
    # plurals
    ("potatoes", "potato"),
    ("cherries", "cherry"),
    ("diced green chilies", "green chili"),
    ("egg yolks", "egg yolk"),
    ("chives", "chive"),
    # plurals that are not plurals
    ("molasses", "molasses"),
    ("asparagus", "asparagus"),
    ("couscous", "couscous"),
    # deliberate merges, and a merge we deliberately do not make
    ("scallions", "green onion"),
    ("garbanzo beans", "chickpea"),
    ("all-purpose flour", "all purpose flour"),
    ("extra virgin olive oil", "olive oil"),
    ("fresh bay leaves", "bay leaf"),
    ("salt & freshly ground black pepper", "salt and pepper"),
    ("confectioners' sugar", "powdered sugar"),
    # an internal "of" belongs to the name
    ("cream of tartar", "cream of tartar"),
]


@pytest.mark.parametrize("raw,expected", CASES)
def test_normalize_ingredient(raw, expected):
    assert normalize_ingredient(raw) == expected


@pytest.mark.parametrize("raw,_", CASES)
def test_idempotent(raw, _):
    once = normalize_ingredient(raw)
    assert normalize_ingredient(once) == once


@pytest.mark.parametrize("raw", ["", "   ", "of", None, 3.0])
def test_meaningless_input_gives_empty_string(raw):
    assert normalize_ingredient(raw) == ""
