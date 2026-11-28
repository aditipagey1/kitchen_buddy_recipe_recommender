"""Load the Task 2 splits into one object every model and evaluator shares.

Indices: users are 0..n_users-1, items 0..n_items-1. Items include the cold ones
(held out of training); `warm_mask` marks the rest. Every user has exactly one
validation and one test item (the split script drops users with fewer than 3
warm interactions).
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from shared.io import load_split
from shared.metrics import bucket_users


@dataclass
class Task2Data:
    n_users: int
    n_items: int
    cold_idx: np.ndarray            # item indices withheld from training
    warm_mask: np.ndarray           # (n_items,) bool, False for cold items
    train_u: np.ndarray
    train_i: np.ndarray
    train_csr: sp.csr_matrix        # (n_users, n_items) 0/1 train positives
    val_item: np.ndarray            # (n_users,)
    test_item: np.ndarray           # (n_users,)
    item_pop: np.ndarray            # (n_items,) train positive counts
    user_bucket: np.ndarray         # (n_users,) "light" / "medium" / "heavy"
    cold_users: np.ndarray          # (n_cold,) user_idx of each sampled cold test interaction
    cold_pos: np.ndarray            # (n_cold,)
    cold_negs: np.ndarray           # (n_cold, 99)
    train_rating: np.ndarray | None = None   # (len(train_u),) rating of each train positive
    train_recency: np.ndarray | None = None  # (len(train_u),) 0 = the user's most recent train like


def build(n_users, n_items, cold_idx, train_u, train_i, val_item, test_item,
          cold_users, cold_pos, cold_negs, train_rating=None, train_recency=None) -> Task2Data:
    cold_idx = np.asarray(cold_idx, dtype=int)
    warm_mask = np.ones(n_items, dtype=bool)
    warm_mask[cold_idx] = False
    train_u, train_i = np.asarray(train_u, dtype=int), np.asarray(train_i, dtype=int)
    csr = sp.csr_matrix((np.ones(len(train_u), dtype=np.float32), (train_u, train_i)),
                        shape=(n_users, n_items))
    counts = np.asarray(csr.sum(axis=1)).ravel()
    return Task2Data(n_users, n_items, cold_idx, warm_mask, train_u, train_i, csr,
                     np.asarray(val_item, dtype=int), np.asarray(test_item, dtype=int),
                     np.asarray(csr.sum(axis=0)).ravel(), bucket_users(counts),
                     np.array(cold_users, dtype=int), np.array(cold_pos, dtype=int),
                     np.array(cold_negs, dtype=int),
                     np.ones(len(train_u)) * 5 if train_rating is None else np.array(train_rating, dtype=float),
                     np.zeros(len(train_u), dtype=int) if train_recency is None else np.array(train_recency, dtype=int))


def load_task2() -> Task2Data:
    maps = load_split("task2_id_maps")
    n_users, n_items = maps["n_users"], maps["n_items"]
    train, val, test = (load_split(f"task2_{n}") for n in ("train", "val", "test"))
    cand = load_split("task2_cold_candidates")

    def one_per_user(df):
        assert df["user_idx"].is_unique, "expected one held-out item per user"
        out = np.full(n_users, -1, dtype=int)
        out[df["user_idx"].to_numpy()] = df["item_idx"].to_numpy()
        assert (out >= 0).all(), "a user is missing a held-out item"
        return out

    data = build(n_users, n_items, maps["cold_item_idx"],
                 train["user_idx"].to_numpy(), train["item_idx"].to_numpy(),
                 one_per_user(val), one_per_user(test),
                 cand["user_idx"].to_numpy(), cand["pos_item_idx"].to_numpy(),
                 np.stack(cand["neg_item_idx"].to_numpy()),
                 train_rating=train["rating"].to_numpy(),
                 train_recency=recency_rank(train))

    # Leakage checks the model code relies on.
    assert data.warm_mask[train["item_idx"].to_numpy()].all(), "a cold item is in train"
    assert data.warm_mask[data.val_item].all() and data.warm_mask[data.test_item].all()
    assert not np.isin(data.cold_negs, data.warm_mask.nonzero()[0]).any(), "cold negatives must be cold"
    return data


def recency_rank(train) -> np.ndarray:
    """0 for each user's most recent train like, 1 for the next, and so on (ties by recipe_id)."""
    order = train.sort_values(["user_idx", "date", "recipe_id"], ascending=[True, False, False])
    rank = order.groupby("user_idx").cumcount()
    return rank.reindex(train.index).to_numpy()


def summary(d: Task2Data) -> dict:
    n_train = len(d.train_u)
    return {"users": d.n_users, "items": d.n_items, "warm_items": int(d.warm_mask.sum()),
            "cold_items": len(d.cold_idx), "train": n_train, "val": len(d.val_item),
            "test": len(d.test_item), "cold_test_queries": len(d.cold_pos),
            "density": n_train / (d.n_users * int(d.warm_mask.sum())),
            "warm_items_without_train": int((d.warm_mask & (d.item_pop == 0)).sum())}


NUTRIENTS = ["calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv",
             "protein_pdv", "sat_fat_pdv", "carbs_pdv"]


@dataclass
class ContentFeatures:
    """Padded ingredient / tag id lists per item. Padding id = vocabulary size."""
    ing_idx: np.ndarray     # (n_items, max_ingredients)
    tag_idx: np.ndarray     # (n_items, max_tags)
    n_ing: int
    n_tag: int
    nutrition: np.ndarray | None = None   # (n_items, 8) standardized nutrients + log minutes


def pad_lists(lists, n_items: int, pad: int) -> np.ndarray:
    """lists: {item_idx: sequence of ids}. Items with no list get an all-pad row."""
    width = max(1, max((len(v) for v in lists.values()), default=1))
    out = np.full((n_items, width), pad, dtype=np.int64)
    for i, v in lists.items():
        out[i, :len(v)] = v
    return out


def load_content_features(n_items: int) -> ContentFeatures:
    """Core ingredients (staples removed) and tags (frequency >= 5) for every Task 2 item."""
    import pandas as pd
    from data_pipeline.paths import PROCESSED_DIR
    from shared.io import load_vocab

    n_ing = len(load_vocab("ingredient")["id_to_ingredient"])
    n_tag = len(load_vocab("tag")["id_to_tag"])
    r = pd.read_parquet(PROCESSED_DIR / "recipes.parquet",
                        columns=["item_idx", "core_ingredient_ids", "tag_ids"])
    r = r[r["item_idx"].notna()]
    idx = r["item_idx"].astype(int).to_numpy()
    assert idx.max() < n_items and len(np.unique(idx)) == len(idx)
    ing = pad_lists(dict(zip(idx, r["core_ingredient_ids"])), n_items, n_ing)
    tag = pad_lists(dict(zip(idx, r["tag_ids"])), n_items, n_tag)
    return ContentFeatures(ing, tag, n_ing, n_tag, nutrition_matrix(n_items, idx))


def nutrition_matrix(n_items: int, idx=None) -> np.ndarray:
    """(n_items, 8): the 7 nutrients plus log(1 + minutes), clipped at the 99th percentile
    (minutes holds int32 sentinels, see docs/data_notes.md) and standardized."""
    import pandas as pd
    from data_pipeline.paths import PROCESSED_DIR
    cols = NUTRIENTS + ["minutes"]
    r = pd.read_parquet(PROCESSED_DIR / "recipes.parquet", columns=["item_idx"] + cols)
    r = r[r["item_idx"].notna()]
    idx = r["item_idx"].astype(int).to_numpy() if idx is None else idx
    raw = np.array(r[cols].to_numpy(dtype=float))   # copy: parquet can hand back a read-only array
    raw[:, -1] = np.log1p(raw[:, -1])
    raw = np.minimum(raw, np.quantile(raw, 0.99, axis=0))
    raw = (raw - raw.mean(0)) / (raw.std(0) + 1e-8)
    out = np.zeros((n_items, raw.shape[1]))
    out[idx] = raw
    return out
