"""Task 3 paths and seeds. Data splits, metrics and logging come from the shared code."""
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data/raw/recipepairs"
FOODCOM = REPO / "data/raw/foodcom"
PROCESSED = REPO / "data/processed"
INTERIM = REPO / "data/interim_task3"
LABELS = REPO / "task3_swaps/labels/alignment_label_sample.csv"   # hand labels, kept in git
MODELS = REPO / "models/task3"
SEED = 258
TRAIN_SEEDS = [258, 259, 260]


def pair_split(pairs):
    """Split label for each pair, from data_pipeline/make_splits.py (split by base recipe)."""
    split = pd.read_parquet(PROCESSED / "splits/task3_pair_split.parquet").set_index("pair_id")["split"]
    return pairs["pair_id"].map(split).values
