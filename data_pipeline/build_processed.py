"""Build ``data/processed/`` from ``data/raw/``.

Run once from the repo root:  python -m data_pipeline.build_processed

Produces recipes.parquet, interactions_all.parquet, pairs.parquet,
ingredient_vocab.json, tag_vocab.json, staples.json and the normalization audit
in docs/. The splits are a separate script (``data_pipeline.make_splits``).
"""

import ast
import collections
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data_pipeline.paths import DOCS_DIR, FOODCOM_DIR, PAIRS_DIR, PROCESSED_DIR
from shared.text import normalize_ingredient

# Order assumed by the dataset docs and verified in verify_nutrition() below.
NUTRIENTS = ["calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv",
             "protein_pdv", "sat_fat_pdv", "carbs_pdv"]

# FDA daily values (2,000 kcal) used to turn PDV back into grams for the
# calorie reconstruction check.
DAILY_VALUE_G = {"total_fat_pdv": 65, "protein_pdv": 50, "carbs_pdv": 300}

# Curated from the top-70 normalized ingredients by recipe frequency. Only
# items a kitchen is assumed to have: seasonings, water, fats, sugar, flour.
# Frequent but recipe-defining items (egg, milk, garlic, onion) stay in the
# core sets -- see docs/data_notes.md.
STAPLES = [
    "salt", "kosher salt", "sea salt", "pepper", "black pepper", "white pepper",
    "salt and pepper", "water", "sugar", "butter", "flour", "all purpose flour",
    "oil", "olive oil", "vegetable oil",
]

MIN_FREQ = 5          # vocabulary cutoff for ingredients and tags
CLIP_QUANTILE = 0.999  # nutrition outliers are clipped, not dropped


def load_recipes() -> pd.DataFrame:
    df = pd.read_csv(FOODCOM_DIR / "RAW_recipes.csv")
    for col in ["tags", "nutrition", "steps", "ingredients"]:
        df[col] = df[col].map(ast.literal_eval)
    df = df.rename(columns={"id": "recipe_id", "submitted": "submitted_date"})
    print(f"[recipes] {len(df):,} rows, {df['recipe_id'].nunique():,} unique ids")
    print(df[["minutes", "n_steps", "n_ingredients"]].describe().loc[["mean", "min", "max"]].to_string())
    print("[recipes] nulls:", df.isna().sum()[lambda s: s > 0].to_dict())
    return df


def load_interactions() -> pd.DataFrame:
    df = pd.read_csv(FOODCOM_DIR / "RAW_interactions.csv")
    before = len(df)
    df = df.drop_duplicates(subset=["user_id", "recipe_id", "date"], keep="last")
    print(f"[interactions] {before:,} rows, {before - len(df):,} duplicate (user, recipe, date) dropped")
    print(f"[interactions] {df['user_id'].nunique():,} users, {df['recipe_id'].nunique():,} recipes")
    return df[["user_id", "recipe_id", "rating", "date", "review"]]


def add_nutrition(df: pd.DataFrame) -> pd.DataFrame:
    assert df["nutrition"].map(len).eq(7).all(), "a nutrition list is not length 7"
    df[NUTRIENTS] = pd.DataFrame(df["nutrition"].tolist(), index=df.index)
    return df.drop(columns="nutrition")


def verify_nutrition(df: pd.DataFrame) -> None:
    """Check the assumed column order against recipes we can reason about."""
    print("\n[nutrition] assumed order:", ", ".join(NUTRIENTS))
    probes = ["chocolate cake", "caesar salad", "dill pickle", "chicken noodle soup",
              "french fries", "fruit salad", "beef jerky"]
    rows = []
    for probe in probes:
        hit = df[df["name"].str.contains(probe, na=False)]
        if len(hit):
            rows.append(hit.iloc[0][["name"] + NUTRIENTS])
    print(pd.DataFrame(rows).to_string(index=False))

    grams = sum(df[c] / 100 * g for c, g in DAILY_VALUE_G.items() if c != "total_fat_pdv")
    est = 9 * df["total_fat_pdv"] / 100 * DAILY_VALUE_G["total_fat_pdv"] + 4 * grams
    ok = df["calories"].between(1, 5000)
    print(f"[nutrition] calories vs 9*fat + 4*(carbs + protein) reconstructed from PDV: "
          f"r = {df.loc[ok, 'calories'].corr(est[ok]):.4f} over {ok.sum():,} recipes")


def clip_nutrition(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[nutrition] outliers (clipped at the %.1f%% quantile, nothing dropped)" % (CLIP_QUANTILE * 100))
    for col in NUTRIENTS:
        hi = df[col].quantile(CLIP_QUANTILE)
        n = int((df[col] > hi).sum())
        print(f"  {col:<16} max {df[col].max():>12,.0f} -> cap {hi:>9,.1f}  ({n:,} recipes)")
        df[col] = df[col].clip(upper=hi)
    return df


def normalize_ingredients(lists: pd.Series) -> pd.Series:
    """Normalize every ingredient string, dropping empties and duplicates."""
    mapping = {raw: normalize_ingredient(raw) for raw in {x for l in lists for x in l}}
    print(f"\n[ingredients] {len(mapping):,} distinct raw strings -> "
          f"{len({v for v in mapping.values() if v}):,} normalized")
    return lists.map(lambda l: list(dict.fromkeys(mapping[x] for x in l if mapping[x])))


def write_audit(raw_lists: pd.Series, norm_lists: pd.Series) -> None:
    """Top-200 raw -> normalized mappings by frequency, for eye-checking."""
    counts = collections.Counter(x for l in raw_lists for x in l)
    rows = [{"raw": raw, "normalized": normalize_ingredient(raw), "mentions": n}
            for raw, n in counts.most_common(200)]
    pd.DataFrame(rows).to_csv(DOCS_DIR / "normalization_audit.csv", index=False)
    print(f"[ingredients] wrote docs/normalization_audit.csv ({len(rows)} rows)")


def build_vocab(lists: pd.Series, kind: str) -> dict:
    freq = collections.Counter(x for l in lists for x in set(l))
    kept = [k for k, n in freq.most_common() if n >= MIN_FREQ]
    print(f"[{kind}] {len(freq):,} distinct, {len(kept):,} with frequency >= {MIN_FREQ}")
    return {f"{kind}_to_id": {k: i for i, k in enumerate(kept)},
            f"id_to_{kind}": kept,
            "freq": [freq[k] for k in kept]}


def to_ids(lists: pd.Series, to_id: dict, drop: set = frozenset()) -> pd.Series:
    return lists.map(lambda l: [to_id[x] for x in l if x in to_id and x not in drop])


def load_pair_recipes() -> pd.DataFrame:
    df = pq.read_table(PAIRS_DIR / "recipes.parquet").to_pandas()
    df = df.rename(columns={"id": "recipe_id", "categories": "pairs_categories"})
    # Their steps are one string; Food.com stores a list, so match that shape.
    df["steps"] = df["steps"].map(lambda s: [p.strip() for p in str(s).split(";") if p.strip()])
    print(f"\n[pairs] {len(df):,} recipes in the RecipePairs dump")
    return df[["recipe_id", "name", "steps", "ingredients", "pairs_categories"]]


def write_pairs() -> set:
    """Write pairs.parquet with a minted pair_id. Returns the recipe ids used."""
    t = pq.read_table(PAIRS_DIR / "pairs.parquet")
    t = t.rename_columns(["base_recipe_id", "target_recipe_id", "name_overlap",
                          "name_iou", "pair_categories"])
    t = t.add_column(0, "pair_id", pa.array(np.arange(t.num_rows), pa.int64()))
    pq.write_table(t, PROCESSED_DIR / "pairs.parquet")
    ids = set(t.column("base_recipe_id").to_pylist()) | set(t.column("target_recipe_id").to_pylist())
    print(f"[pairs] wrote pairs.parquet: {t.num_rows:,} pairs over {len(ids):,} recipes")
    return ids


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    recipes = add_nutrition(load_recipes())
    interactions = load_interactions()
    verify_nutrition(recipes)
    recipes = clip_nutrition(recipes)

    raw_ingredients = recipes["ingredients"]
    recipes["ingredients"] = normalize_ingredients(raw_ingredients)
    write_audit(raw_ingredients, recipes["ingredients"])

    pair_recipes = load_pair_recipes()
    pair_recipes["ingredients"] = normalize_ingredients(pair_recipes["ingredients"])

    # Unify: Food.com is the richer source, RecipePairs adds recipes it has not seen.
    extra = pair_recipes[~pair_recipes["recipe_id"].isin(recipes["recipe_id"])]
    recipes["source"] = np.where(recipes["recipe_id"].isin(pair_recipes["recipe_id"]), "both", "foodcom")
    extra = extra.assign(source="pairs", tags=[[] for _ in range(len(extra))])
    recipes = pd.concat([recipes, extra], ignore_index=True)
    recipes["n_steps"] = recipes["n_steps"].fillna(recipes["steps"].map(len))
    recipes["n_ingredients"] = recipes["n_ingredients"].fillna(recipes["ingredients"].map(len))
    print("[recipes] source:", recipes["source"].value_counts().to_dict())

    ing_vocab = build_vocab(recipes["ingredients"], "ingredient")
    tag_vocab = build_vocab(recipes["tags"], "tag")

    staples = [s for s in STAPLES if s in ing_vocab["ingredient_to_id"]]
    assert len(staples) == len(STAPLES), f"not in vocab: {set(STAPLES) - set(staples)}"
    mentions = sum(x in set(staples) for l in recipes["ingredients"] for x in l)
    total = sum(len(l) for l in recipes["ingredients"])
    print(f"[staples] {len(staples)} staples cover {100 * mentions / total:.1f}% of ingredient mentions")

    recipes["ingredient_ids"] = to_ids(recipes["ingredients"], ing_vocab["ingredient_to_id"])
    recipes["core_ingredient_ids"] = to_ids(recipes["ingredients"], ing_vocab["ingredient_to_id"], set(staples))
    recipes["tag_ids"] = to_ids(recipes["tags"], tag_vocab["tag_to_id"])
    recipes["item_idx"] = pd.Series(pd.NA, index=recipes.index, dtype="Int64")  # filled by make_splits

    pair_ids = write_pairs()
    missing = pair_ids - set(recipes["recipe_id"])
    assert not missing, f"{len(missing):,} recipes referenced by pairs.parquet are absent"

    cols = ["recipe_id", "item_idx", "name", "minutes", "n_steps", "n_ingredients", "tags",
            "ingredients", "ingredient_ids", "core_ingredient_ids", "tag_ids", "steps",
            "description", *NUTRIENTS, "pairs_categories", "source"]
    recipes[cols].to_parquet(PROCESSED_DIR / "recipes.parquet", index=False)
    interactions.to_parquet(PROCESSED_DIR / "interactions_all.parquet", index=False)
    for name, vocab in [("ingredient_vocab", ing_vocab), ("tag_vocab", tag_vocab)]:
        (PROCESSED_DIR / f"{name}.json").write_text(json.dumps(vocab))
    (PROCESSED_DIR / "staples.json").write_text(json.dumps(
        {"staples": staples, "share_of_ingredient_mentions": round(mentions / total, 4)}, indent=2))
    print(f"\n[done] wrote {len(recipes):,} recipes and {len(interactions):,} interactions to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
