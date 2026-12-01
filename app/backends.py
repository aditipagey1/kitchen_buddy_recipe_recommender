"""
Connects the app to the real model code, falling back to placeholders (owner: Aditya).

For each component, the real function is used when its code is in the repo AND
its data / model files load; otherwise the placeholder from app/stubs.py is
used and the app says so. No code changes are needed when a teammate's API
lands: restart the app and it picks the real one up.
"""

import time
from pathlib import Path
from dataclasses import dataclass, field

from app import stubs

NUTRIENTS = ["calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv", "sat_fat_pdv", "carbs_pdv"]
DIETS = ["vegan", "vegetarian", "gluten_free", "dairy_free", "nut_free"]


@dataclass
class Backend:
    name: str                       # what the app shows, e.g. "Task 1: spin up a recipe"
    fn: object                      # the function to call
    real: bool                      # True = teammate's model, False = placeholder
    note: str = ""                  # why the placeholder is used
    timings: list = field(default_factory=list)
    stub: object = None             # placeholder to fall back on if the real model's files are missing

    def __call__(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return self.fn(*args, **kwargs)
        except FileNotFoundError as e:
            # a component with no warm-up only finds missing files on its first call:
            # switch to the placeholder for the rest of the run instead of crashing
            if not self.real or self.stub is None:
                raise
            self.fn, self.real, self.note = self.stub, False, f"data or model files missing: {e}"
            return self.fn(*args, **kwargs)
        finally:
            self.timings.append(time.perf_counter() - start)


def _load(name, module, attr, warm=None, stub=None):
    """Import module.attr; if the module has a warm-up function, run it so missing
    data shows up now rather than on the first click."""
    try:
        mod = __import__(module, fromlist=[attr])
        fn = getattr(mod, attr)
        if warm and hasattr(mod, warm):
            getattr(mod, warm)()
        return Backend(name, fn, True, stub=stub)
    except ImportError as e:
        return Backend(name, stub, False, f"code not in the repo yet ({e.name})")
    except FileNotFoundError as e:
        return Backend(name, stub, False, f"data or model files missing: {e}")
    except Exception as e:      # anything else: keep the app usable, show why
        return Backend(name, stub, False, f"{type(e).__name__}: {e}")


def load_backends():
    """Everything the app calls, real where available."""
    b = {
        "pantry": _load("Task 1: spin up a recipe", "task1_retrieval.api", "recommend_from_pantry",
                        warm="warm_up", stub=stubs.recommend_from_pantry),
        "similar": _load("Task 2: cooked before", "task2_recsys.api", "recommend_similar",
                         warm="warm_up", stub=stubs.recommend_similar),
        "swaps": _load("Task 3: swaps", "task3_swaps.api", "suggest_swaps",
                       warm="warm_up", stub=stubs.suggest_swaps),
        "rewrite": _load("Stretch: rewrite steps", "task3_swaps.textgen", "rewrite_steps",
                         warm="warm_up", stub=stubs.rewrite_steps),
    }
    try:
        from shared.diet import DIETS as real_diets      # stretch goal: only shown if it exists
        b["diets"] = list(real_diets)
    except ImportError:
        b["diets"] = None
    return b


def load_ingredient_names():
    """Ingredient names for autocomplete, most common first
    (Shivam's vocabulary is already stored in that order)."""
    try:
        from shared.io import load_vocab
        return list(load_vocab("ingredient")["id_to_ingredient"]), True
    except Exception:
        return stubs.SAMPLE_INGREDIENTS, False


def load_recipe_catalog():
    """(recipe_id, name) table for searching recipes by name in the "Cooked before" tab.

    Only recipes Task 2's model knows can be used as liked recipes (it covers the ~38K recipes
    with enough likes to train on), so its own recipe list is used when it exists; otherwise
    every recipe, then the placeholder sample."""
    import json
    import pandas as pd
    task2_names = Path(__file__).resolve().parents[1] / "models" / "task2" / "recipe_names.json"
    try:
        names = json.loads(task2_names.read_text(encoding="utf-8"))
        recipes = pd.DataFrame([(int(r), n) for r, n in names.items() if n], columns=["recipe_id", "name"])
        if not recipes.empty:
            return recipes, True
    except (OSError, ValueError):
        pass
    try:
        from shared.io import load_recipes
        recipes = load_recipes()[["recipe_id", "name"]].dropna()
        return recipes.reset_index(drop=True), True
    except Exception:
        rows = [(rid, r["name"]) for rid, r in stubs.SAMPLE_RECIPES.items()]
        return pd.DataFrame(rows, columns=["recipe_id", "name"]), False
