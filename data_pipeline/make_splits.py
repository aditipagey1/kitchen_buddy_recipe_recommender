"""Build every shared split into ``data/processed/splits/``.

Run once from the repo root, after build_processed:

    python -m data_pipeline.make_splits

Seed 258 everywhere. Nobody re-splits the data; if a split looks wrong, tell
Shivam. Writes the summary to docs/split_summary.md.
"""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data_pipeline.paths import DOCS_DIR, PROCESSED_DIR, SEED, SPLITS_DIR

POSITIVE_RATING = 4     # ratings >= 4 are positives (complete_guide.md section 4)
CORE = 5                # 5-core filter
COLD_FRAC = 0.10        # share of items held out as cold
MIN_WARM = 3            # a user needs train + val + test
N_NEGATIVES = 99        # sampled negatives per cold test interaction
MAX_COLD_CANDIDATES = 20_000

funnel: list[tuple[str, int, int, int]] = []


def record(stage: str, df: pd.DataFrame) -> None:
    funnel.append((stage, len(df), df["user_id"].nunique(), df["recipe_id"].nunique()))
    print(f"  {stage:<34} {len(df):>10,} rows  {df['user_id'].nunique():>8,} users  {df['recipe_id'].nunique():>8,} items")


def split_80_10_10(keys: np.ndarray, rng: np.random.Generator) -> pd.Series:
    """Random 80/10/10 label per key."""
    keys = np.asarray(keys)
    draw = rng.permutation(len(keys))
    labels = np.empty(len(keys), dtype=object)
    n_train, n_val = int(0.8 * len(keys)), int(0.9 * len(keys))
    labels[draw[:n_train]] = "train"
    labels[draw[n_train:n_val]] = "val"
    labels[draw[n_val:]] = "test"
    return pd.Series(labels, index=keys)


def five_core(df: pd.DataFrame) -> pd.DataFrame:
    """Drop users and items with fewer than CORE interactions until stable."""
    while True:
        before = len(df)
        df = df[df.groupby("user_id")["recipe_id"].transform("size") >= CORE]
        df = df[df.groupby("recipe_id")["user_id"].transform("size") >= CORE]
        if len(df) == before:
            return df


def leave_last_two(df: pd.DataFrame) -> pd.Series:
    """Per user: latest = test, one before = val, rest = train (ties by recipe_id)."""
    order = df.sort_values(["user_id", "date", "recipe_id"])
    rank = order.groupby("user_id").cumcount(ascending=False)
    return rank.map({0: "test", 1: "val"}).fillna("train").reindex(df.index)


def task1_split(recipes: pd.DataFrame, rng: np.random.Generator) -> None:
    labels = split_80_10_10(recipes["recipe_id"].to_numpy(), rng)
    out = labels.rename_axis("recipe_id").rename("split").reset_index()
    out.to_parquet(SPLITS_DIR / "task1_recipe_split.parquet", index=False)
    print("[task1]", out["split"].value_counts().to_dict())


def task3_split(rng: np.random.Generator) -> None:
    pairs = pq.read_table(PROCESSED_DIR / "pairs.parquet",
                          columns=["pair_id", "base_recipe_id"]).to_pandas()
    bases = pairs["base_recipe_id"].unique()
    labels = split_80_10_10(bases, rng)
    pairs["split"] = pairs["base_recipe_id"].map(labels)
    pairs[["pair_id", "split"]].to_parquet(SPLITS_DIR / "task3_pair_split.parquet", index=False)
    print(f"[task3] {len(bases):,} base recipes ->", pairs["split"].value_counts().to_dict())
    # Leakage check: a base recipe must not appear in two splits.
    assert pairs.groupby("base_recipe_id")["split"].nunique().eq(1).all()


def cold_candidates(cold_test: pd.DataFrame, train: pd.DataFrame, seen: pd.Series,
                    cold_idx: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """99 cold items the user never interacted with, per sampled cold positive.

    ``seen`` maps user_idx -> set of item_idx the user has any interaction with,
    so the exclusion happens in index space like the sampled negatives.
    """
    eligible = cold_test[cold_test["user_id"].isin(train["user_id"])]
    if len(eligible) > MAX_COLD_CANDIDATES:
        eligible = eligible.sample(MAX_COLD_CANDIDATES, random_state=SEED)
    rows = []
    for user_idx, pos in eligible[["user_idx", "item_idx"]].itertuples(index=False):
        draw = rng.permutation(cold_idx)
        allowed = draw[(draw != pos) & ~np.isin(draw, list(seen.get(user_idx, set())))]
        assert len(allowed) >= N_NEGATIVES, f"user {user_idx} has too few unseen cold items"
        rows.append({"user_idx": user_idx, "pos_item_idx": pos,
                     "neg_item_idx": allowed[:N_NEGATIVES].tolist()})
    print(f"[task2] cold candidates: {len(rows):,} positives x {N_NEGATIVES} negatives")
    return pd.DataFrame(rows)


def task2_splits(interactions: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """All Task 2 files. Returns the recipe ids that became core items."""
    print("\n[task2] funnel")
    record("raw interactions", interactions)
    pos = interactions[interactions["rating"] >= POSITIVE_RATING]
    record(f"positives (rating >= {POSITIVE_RATING})", pos)
    core = five_core(pos)
    record(f"{CORE}-core", core)

    items = core["recipe_id"].unique()
    n_cold = int(COLD_FRAC * len(items))
    cold_items = rng.choice(items, n_cold, replace=False)
    cold = core[core["recipe_id"].isin(cold_items)]
    warm = core[~core["recipe_id"].isin(cold_items)]
    record("cold (held-out items)", cold)
    record("warm", warm)

    enough = warm.groupby("user_id")["recipe_id"].transform("size") >= MIN_WARM
    print(f"  dropped {warm.loc[~enough, 'user_id'].nunique():,} users with < {MIN_WARM} warm interactions "
          f"({(~enough).sum():,} interactions)")
    warm = warm[enough]
    record(f"warm, users with >= {MIN_WARM}", warm)

    # Index maps cover every core item, cold included, so a model can score them.
    users = np.sort(warm["user_id"].unique())
    all_items = np.sort(np.concatenate([warm["recipe_id"].unique(), cold_items]))
    user_to_idx = {int(u): i for i, u in enumerate(users)}
    item_to_idx = {int(r): i for i, r in enumerate(all_items)}

    def index(df: pd.DataFrame) -> pd.DataFrame:
        df = df[df["user_id"].isin(user_to_idx)].copy()
        df["user_idx"] = df["user_id"].map(user_to_idx)
        df["item_idx"] = df["recipe_id"].map(item_to_idx)
        return df[["user_idx", "item_idx", "user_id", "recipe_id", "rating", "date"]]

    warm, cold = index(warm), index(cold)
    warm["split"] = leave_last_two(warm)
    for name, part in warm.groupby("split"):
        part.drop(columns="split").to_parquet(SPLITS_DIR / f"task2_{name}.parquet", index=False)
        record(f"task2_{name}", part)
    cold.to_parquet(SPLITS_DIR / "task2_cold_test.parquet", index=False)
    record("task2_cold_test", cold)

    cold_idx = np.array([item_to_idx[int(r)] for r in cold_items])
    train = warm[warm["split"] == "train"]
    # Every interaction a user has with a core item, in index space.
    seen = (interactions.assign(u=interactions["user_id"].map(user_to_idx),
                                i=interactions["recipe_id"].map(item_to_idx))
            .dropna(subset=["u", "i"]).groupby("u")["i"].agg(set))
    cold_candidates(cold, train, seen, cold_idx, rng).to_parquet(
        SPLITS_DIR / "task2_cold_candidates.parquet", index=False)

    # Ratings task: the same users and warm items, but every rating value.
    ratings = index(interactions[interactions["user_id"].isin(user_to_idx)
                                 & interactions["recipe_id"].isin(set(warm["recipe_id"]))])
    ratings["split"] = leave_last_two(ratings)
    for name, part in ratings.groupby("split"):
        part.drop(columns="split").to_parquet(SPLITS_DIR / f"task2_ratings_{name}.parquet", index=False)
        record(f"task2_ratings_{name}", part)

    (SPLITS_DIR / "task2_cold_items.json").write_text(json.dumps([int(i) for i in cold_items]))
    (SPLITS_DIR / "task2_id_maps.json").write_text(json.dumps({
        "user_id_to_idx": user_to_idx, "recipe_id_to_idx": item_to_idx,
        "n_users": len(user_to_idx), "n_items": len(item_to_idx),
        "cold_item_idx": sorted(int(i) for i in cold_idx)}))
    print(f"[task2] {len(user_to_idx):,} users x {len(item_to_idx):,} items "
          f"({len(cold_idx):,} cold), density {len(warm) / (len(user_to_idx) * len(item_to_idx)):.2e}")
    return all_items


def check_leakage() -> None:
    cold = set(json.loads((SPLITS_DIR / "task2_cold_items.json").read_text()))
    parts = {n: pd.read_parquet(SPLITS_DIR / f"task2_{n}.parquet") for n in ["train", "val", "test"]}
    for name, df in parts.items():
        assert not (set(df["recipe_id"]) & cold), f"cold items leaked into task2_{name}"
    train_users = set(parts["train"]["user_idx"])
    for name in ["val", "test"]:
        assert set(parts[name]["user_idx"]) <= train_users, f"task2_{name} has users absent from train"
    seen = pd.concat([df.assign(part=n) for n, df in parts.items()])
    assert not seen.duplicated(["user_idx", "item_idx"]).any(), "a (user, item) pair is in two warm splits"
    print("[checks] no cold leakage, every val/test user is in train, no repeated (user, item)")


def write_summary() -> None:
    rows = ["| stage | rows | users | items |", "| --- | ---: | ---: | ---: |"]
    rows += [f"| {stage} | {n:,} | {u:,} | {i:,} |" for stage, n, u, i in funnel]
    text = ["# Split summary", "",
            f"Generated by `data_pipeline/make_splits.py` (seed {SEED}). Do not edit by hand.",
            "", *rows, ""]
    (DOCS_DIR / "split_summary.md").write_text("\n".join(text))
    print(f"\n[done] wrote docs/split_summary.md and {len(list(SPLITS_DIR.glob('*')))} files to {SPLITS_DIR}")


def main() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    recipes = pd.read_parquet(PROCESSED_DIR / "recipes.parquet",
                              columns=["recipe_id", "item_idx", "source"])
    task1_split(recipes, rng)
    core_items = task2_splits(pd.read_parquet(PROCESSED_DIR / "interactions_all.parquet"), rng)
    task3_split(rng)
    check_leakage()

    # Backfill item_idx for the core Task 2 items, cold included.
    item_to_idx = json.loads((SPLITS_DIR / "task2_id_maps.json").read_text())["recipe_id_to_idx"]
    full = pd.read_parquet(PROCESSED_DIR / "recipes.parquet")
    full["item_idx"] = full["recipe_id"].astype(str).map(item_to_idx).astype("Int64")
    full.to_parquet(PROCESSED_DIR / "recipes.parquet", index=False)
    print(f"[recipes] item_idx set for {full['item_idx'].notna().sum():,} of {len(core_items):,} core items")

    write_summary()


if __name__ == "__main__":
    main()
