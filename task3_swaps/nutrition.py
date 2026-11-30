"""Step 6: nutrition-effect models.

Nutrition is stored per recipe (Food.com, via data/processed/recipes.parquet), never per ingredient,
and there are no quantities. So a swap's effect is estimated two ways:
  1. empirical: mean nutrition(target) - nutrition(base) over clean single-swap
     training pairs where a -> b happened;
  2. regression: predict nutrition from the ingredient set, effect = f(x with a
     replaced by b) - f(x).
Both are then checked against the real change on held-out clean pairs.
"""
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.linear_model import Ridge
from torch import nn

from shared.metrics import bootstrap_ci
from shared.results import log_result
from task3_swaps.config import MODELS, PROCESSED, REPO, SEED, TRAIN_SEEDS
from task3_swaps.pairs import load_recipes
from task3_swaps.swaps import DEVICE

NUTRIENTS = ["calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv",
             "sat_fat_pdv", "carbs_pdv"]
MIN_PAIRS = 5        # empirical effect needs at least this many clean pairs
TABLES = REPO / "results/task3_tables"


def load_nutrition():
    """Per-recipe nutrition from the shared recipes table (each nutrient clipped at its 99.9%
    quantile by data_pipeline.build_processed; RecipePairs-only recipes have none).
    On top of that, recipes in the top 0.5% of any nutrient are dropped: clipping keeps
    data-entry errors such as 400k-calorie recipes at the cap, and those swamp the
    recipe-to-recipe nutrition differences the effect estimates are built from.
    Returns (table, n_dropped)."""
    recipes = pd.read_parquet(PROCESSED / "recipes.parquet", columns=["recipe_id", *NUTRIENTS])
    nut = recipes.dropna().set_index("recipe_id")
    keep = (nut <= nut.quantile(0.995)).all(axis=1)
    return nut[keep], int((~keep).sum())


def calorie_check(nut):
    """Order check: calories should be ~ 9*fat_g + 4*carb_g + 4*protein_g, with
    daily values of 65 g fat, 300 g carbs, 50 g protein (Food.com's 2000 kcal basis)."""
    implied = (9 * 0.65 * nut["total_fat_pdv"] + 4 * 3.0 * nut["carbs_pdv"]
               + 4 * 0.5 * nut["protein_pdv"])
    return float(np.corrcoef(implied, nut["calories"])[0, 1]), float(
        (nut["calories"] / implied.replace(0, np.nan)).median())


def multi_hot(ingredient_lists, idx):
    rows = np.repeat(np.arange(len(ingredient_lists)), [len(x) for x in ingredient_lists])
    cols = [idx[i] for x in ingredient_lists for i in x]
    return sp.csr_matrix((np.ones(len(cols), dtype=np.float32), (rows, cols)),
                         shape=(len(ingredient_lists), len(idx)))


def regression_split(recipe_ids):
    """Recipes in any val/test pair stay out of regression training, so the
    effect validation on held-out pairs is not scored on memorised recipes."""
    diffs = pd.read_parquet(PROCESSED / "task3_pair_diffs.parquet")
    split = pd.Series("train", index=recipe_ids)
    for s in ("val", "test"):
        d = diffs[diffs["split"] == s]
        ids = np.union1d(d["base_recipe_id"], d["target_recipe_id"])
        split[split.index.isin(ids)] = s
    return split.values


class NutritionMLP(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(V, 256), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(256, len(NUTRIENTS)))

    def forward(self, x):
        return self.net(x)


def train_mlp(X, Y, Xv, Yv, seed, epochs=15, batch=1024):
    """Predicts log1p(nutrition); keeps the epoch with lowest validation MSE (log scale)."""
    torch.manual_seed(seed)
    model = NutritionMLP(X.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    y = torch.tensor(np.log1p(Y), device=DEVICE)
    xv = torch.tensor(Xv.toarray(), device=DEVICE)
    yv = torch.tensor(np.log1p(Yv), device=DEVICE)
    best, best_state = np.inf, None
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.train()
        for ix in np.array_split(rng.permutation(X.shape[0]), X.shape[0] // batch):
            xb = torch.tensor(X[ix].toarray(), device=DEVICE)
            loss = nn.functional.mse_loss(model(xb), y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(nn.functional.mse_loss(model(xv), yv))
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model


class Regressor:
    """Common predict() for ridge and MLP; both are fitted on log1p(nutrition)."""

    def __init__(self, kind, model):
        self.kind, self.model = kind, model

    def predict(self, X):
        if self.kind == "ridge":
            return np.expm1(self.model.predict(X))
        with torch.no_grad():
            x = torch.tensor(X.toarray() if sp.issparse(X) else X, device=DEVICE)
            return np.expm1(self.model(x).cpu().numpy())


def swap_effect(reg, X_base, a, b):
    """f(x with a -> b) - f(x) for rows of X_base (dense float32), one swap per row."""
    Xs = X_base.copy()
    Xs[np.arange(len(a)), a] = 0
    Xs[np.arange(len(b)), b] = 1
    return reg.predict(Xs) - reg.predict(X_base)


def empirical_table(nut):
    """Mean nutrition change of each a -> b over clean (direct) training pairs."""
    sw = pd.read_parquet(PROCESSED / "task3_swaps.parquet")
    sw = sw[(sw["method"] == "direct") & (sw["split"] == "train")]
    sw = sw[sw["base_recipe_id"].isin(nut.index) & sw["target_recipe_id"].isin(nut.index)]
    delta = nut.loc[sw["target_recipe_id"]].values - nut.loc[sw["base_recipe_id"]].values
    d = pd.DataFrame(delta, columns=NUTRIENTS)
    d["ingredient_from"], d["ingredient_to"] = sw["ingredient_from"].values, sw["ingredient_to"].values
    g = d.groupby(["ingredient_from", "ingredient_to"])
    table = g[NUTRIENTS].mean()
    table["n_pairs"] = g.size()
    return table[table["n_pairs"] >= MIN_PAIRS]


def validate_effects(nut, emp, reg, idx, recipes):
    """Sign agreement and correlation with the real change, on held-out clean test pairs."""
    sw = pd.read_parquet(PROCESSED / "task3_swaps.parquet")
    sw = sw[(sw["method"] == "direct") & (sw["split"] == "test")]
    sw = sw[sw["base_recipe_id"].isin(nut.index) & sw["target_recipe_id"].isin(nut.index)]
    actual = nut.loc[sw["target_recipe_id"]].values - nut.loc[sw["base_recipe_id"]].values

    ings = recipes.set_index("id")["ingredients"]
    X = multi_hot(ings.loc[sw["base_recipe_id"]].tolist(), idx).toarray()
    a = sw["ingredient_from"].map(idx).values
    b = sw["ingredient_to"].map(idx).values
    pred = {"regression": swap_effect(reg, X, a, b)}
    keys = list(zip(sw["ingredient_from"], sw["ingredient_to"]))
    has_emp = np.array([k in emp.index for k in keys])
    pred["empirical"] = np.full_like(actual, np.nan)
    pred["empirical"][has_emp] = emp.loc[[k for k, h in zip(keys, has_emp) if h], NUTRIENTS].values

    rows = []
    for method, p in pred.items():
        m = ~np.isnan(p[:, 0])
        for j, n in enumerate(NUTRIENTS):
            nz = m & (actual[:, j] != 0)
            sign = float((np.sign(p[nz, j]) == np.sign(actual[nz, j])).mean())
            corr = float(np.corrcoef(p[m, j], actual[m, j])[0, 1])
            log_result("task3", "effect_validation", method, "sign_agreement", sign,
                       n=int(nz.sum()), extra={"nutrient": n})
            log_result("task3", "effect_validation", method, "corr", corr,
                       n=int(m.sum()), extra={"nutrient": n})
            rows.append({"method": method, "nutrient": n, "n": int(m.sum()),
                         "sign_agreement": sign, "corr": corr})
    return pd.DataFrame(rows), float(has_emp.mean())


def main():
    from gensim.models import Word2Vec
    TABLES.mkdir(parents=True, exist_ok=True)
    nut, n_dropped = load_nutrition()
    corr, ratio = calorie_check(nut)
    print(f"nutrition rows {len(nut)}, dropped outliers {n_dropped}, "
          f"calorie check corr {corr:.3f}, median ratio {ratio:.2f}")

    recipes = load_recipes()
    vocab = list(Word2Vec.load(str(MODELS / "ingredient_w2v.model")).wv.index_to_key)
    idx = {w: i for i, w in enumerate(vocab)}
    r = recipes[recipes["id"].isin(nut.index)].reset_index(drop=True)
    print("recipes with nutrition and a Recipe Pairs ingredient list:", len(r))
    X = multi_hot(r["ingredients"].tolist(), idx)
    Y = nut.loc[r["id"], NUTRIENTS].values.astype(np.float32)
    split = regression_split(r["id"].values)
    tr, va, te = (split == "train"), (split == "val"), (split == "test")

    def score(name, pred, seeds=None):
        out = []
        for j, n in enumerate(NUTRIENTS):
            err = (pred[:, j] - Y[te, j]) ** 2
            mse = err.mean()
            r2 = 1 - mse / Y[te, j].var()
            log_result("task3", "nutrition_reg", name, "mse", mse, ci=bootstrap_ci(err),
                       n=int(te.sum()), extra={"nutrient": n, "seeds": seeds})
            log_y = np.log1p(Y[te, j])
            r2_log = 1 - ((np.log1p(np.maximum(pred[:, j], 0)) - log_y) ** 2).mean() / log_y.var()
            log_result("task3", "nutrition_reg", name, "r2", r2, n=int(te.sum()),
                       extra={"nutrient": n, "seeds": seeds})
            log_result("task3", "nutrition_reg", name, "r2_log", r2_log, n=int(te.sum()),
                       extra={"nutrient": n, "seeds": seeds})
            out.append({"model": name, "nutrient": n, "mse": mse, "r2": r2, "r2_log": r2_log})
        return out

    rows = score("mean_nutrition", np.tile(Y[tr].mean(0), (te.sum(), 1)))

    best_alpha, best_v = None, np.inf
    for alpha in (0.001, 0.01, 0.1, 1, 10):
        v = ((Ridge(alpha=alpha).fit(X[tr], np.log1p(Y[tr])).predict(X[va]) - np.log1p(Y[va])) ** 2).mean()
        if v < best_v:
            best_alpha, best_v = alpha, v
    ridge = Regressor("ridge", Ridge(alpha=best_alpha).fit(X[tr], np.log1p(Y[tr])))
    rows += score("ridge", ridge.predict(X[te]))
    print("ridge alpha", best_alpha)

    mlp_preds, mlps = [], []
    for seed in TRAIN_SEEDS:
        m = Regressor("mlp", train_mlp(X[tr], Y[tr], X[va], Y[va], seed))
        mlps.append(m)
        mlp_preds.append(m.predict(X[te]))
    rows += score("mlp", np.mean(mlp_preds, axis=0), seeds=TRAIN_SEEDS)
    reg_table = pd.DataFrame(rows)
    reg_table.to_csv(TABLES / "nutrition_reg.csv", index=False)
    print(reg_table.pivot(index="nutrient", columns="model", values=["r2", "r2_log"]).round(3))

    # Regressor used for swap effects: the better of ridge / mlp on validation MSE (log scale).
    val_mse = {"ridge": ((np.log1p(ridge.predict(X[va])) - np.log1p(Y[va])) ** 2).mean(),
               "mlp": ((np.log1p(mlps[0].predict(X[va])) - np.log1p(Y[va])) ** 2).mean()}
    reg = ridge if val_mse["ridge"] <= val_mse["mlp"] else mlps[0]
    print("effect regressor:", reg.kind, val_mse)

    emp = empirical_table(nut)
    print("empirical swaps with >=", MIN_PAIRS, "clean pairs:", len(emp))
    val_table, emp_cov = validate_effects(nut, emp, reg, idx, recipes)
    val_table.to_csv(TABLES / "effect_validation.csv", index=False)
    print(val_table.round(3).to_string(), "\nempirical coverage on test clean pairs:", round(emp_cov, 3))

    emp.to_parquet(MODELS / "empirical_effects.parquet")
    with open(MODELS / "nutrition.pkl", "wb") as f:
        pickle.dump({"kind": reg.kind,
                     "ridge": ridge.model,
                     "mlp_state": {k: v.cpu() for k, v in mlps[0].model.state_dict().items()},
                     "sigma": nut.loc[r["id"][tr]].std().to_dict(),
                     "calorie_check": {"corr": corr, "median_ratio": ratio},
                     "n_outliers_dropped": n_dropped}, f)
    nut.to_parquet(MODELS / "recipe_nutrition.parquet")


if __name__ == "__main__":
    main()
