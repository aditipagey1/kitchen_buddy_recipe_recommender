"""Filesystem layout for the data pipeline, so no script hardcodes a relative path."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = REPO_ROOT / "data" / "raw"
FOODCOM_DIR = RAW_DIR / "foodcom"
PAIRS_DIR = RAW_DIR / "recipepairs"

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"

DOCS_DIR = REPO_ROOT / "docs"
MODELS_DIR = REPO_ROOT / "models"

# Seed 258 for every data decision (complete_guide.md section 4).
SEED = 258
