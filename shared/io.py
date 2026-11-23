"""Loaders for the processed data, so everyone reads the same files the same way.

Works from the repo root and from ``notebooks/``:

    from shared.io import load_recipes, load_split
    recipes = load_recipes()
    split = load_split("task1_recipe_split")

Parquet reads are cached, so calling a loader twice in a notebook is free.
Files are produced by ``data_pipeline.build_processed`` and
``data_pipeline.make_splits``; nobody writes here by hand.
"""

import json
from functools import lru_cache

import pandas as pd

from data_pipeline.paths import PROCESSED_DIR, SPLITS_DIR


def _read(path):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run `python -m data_pipeline.build_processed` and "
            "`python -m data_pipeline.make_splits` from the repo root."
        )
    return pd.read_parquet(path) if path.suffix == ".parquet" else json.loads(path.read_text())


@lru_cache(maxsize=None)
def load_recipes() -> pd.DataFrame:
    """481k recipes: ids, name, ingredients, nutrition, tags, source."""
    return _read(PROCESSED_DIR / "recipes.parquet")


@lru_cache(maxsize=None)
def load_interactions() -> pd.DataFrame:
    """1.1M interactions: user_id, recipe_id, rating, date, review."""
    return _read(PROCESSED_DIR / "interactions_all.parquet")


@lru_cache(maxsize=None)
def load_pairs() -> pd.DataFrame:
    """6.9M base -> target recipe pairs with name overlap, IOU and categories."""
    return _read(PROCESSED_DIR / "pairs.parquet")


@lru_cache(maxsize=None)
def load_vocab(name: str = "ingredient") -> dict:
    """"ingredient" or "tag" vocabulary: {x_to_id, id_to_x, freq}."""
    return _read(PROCESSED_DIR / f"{name}_vocab.json")


@lru_cache(maxsize=None)
def load_staples() -> list:
    """The staple ingredients excluded from core_ingredient_ids."""
    return _read(PROCESSED_DIR / "staples.json")["staples"]


@lru_cache(maxsize=None)
def load_split(name: str):
    """Any file in processed/splits/ by name, with or without its extension.

    e.g. "task1_recipe_split", "task2_train", "task2_id_maps".
    """
    for suffix in (".parquet", ".json"):
        path = SPLITS_DIR / f"{name.removesuffix(suffix)}{suffix}"
        if path.exists():
            return _read(path)
    available = sorted(p.stem for p in SPLITS_DIR.glob("*"))
    raise FileNotFoundError(f"no split named {name!r} in {SPLITS_DIR}. Available: {available}")
