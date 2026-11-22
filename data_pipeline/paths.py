"""Shared filesystem layout for the data pipeline.

Every script and notebook resolves paths through here so that nobody hardcodes a
relative path that only works from one directory.
"""

from __future__ import annotations

from pathlib import Path

# .../kitchen_buddy_recipe_recommender/data_pipeline/paths.py -> repo root
REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FOODCOM_DIR = RAW_DIR / "foodcom"
PAIRS_DIR = RAW_DIR / "recipepairs"

PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"

DOCS_DIR = REPO_ROOT / "docs"
MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"

# Seed 258 for every data decision (see complete_guide.md section 4).
SEED = 258


def ensure_dirs() -> None:
    """Create the directories the pipeline writes into."""
    for d in (FOODCOM_DIR, PAIRS_DIR, PROCESSED_DIR, SPLITS_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
