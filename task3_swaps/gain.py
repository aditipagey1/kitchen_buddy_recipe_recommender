"""Step 8: gain term, swap score, and the health-gain evaluation.

score(swap) = plausibility(a -> b | recipe) x gain(swap | user targets)
gain        = sum_n weight_n * s_n * delta_n / sigma_n   (s_n = -1 for "lower", +1 for "higher")
Hard limits: a swap whose predicted value breaks a limit is dropped.
"""
import pickle

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec

from shared.metrics import bootstrap_ci
from shared.results import log_result
from task3_swaps.config import MODELS, PROCESSED, REPO, SEED
from task3_swaps.nutrition import NUTRIENTS, NutritionMLP, Regressor, multi_hot
from task3_swaps.swaps import DEVICE, Features, make_model

TABLES = REPO / "results/task3_tables"

# A nutrition goal also tells the swap scorer which kind of variant the user wants.
TARGET_TO_CATEGORY = {"calories": "low_calorie", "sugar_pdv": "low_sugar",
                      "sodium_pdv": "low_sodium", "total_fat_pdv": "low_fat",
                      "sat_fat_pdv": "low_fat", "carbs_pdv": "low_carb"}

PROFILES = {
    "low_calorie": {"calories": {"direction": "lower", "weight": 1.0, "limit": None}},
    "low_sugar": {"sugar_pdv": {"direction": "lower", "weight": 1.0, "limit": None}},
    "high_protein": {"protein_pdv": {"direction": "higher", "weight": 1.0, "limit": None}},
    "low_sodium": {"sodium_pdv": {"direction": "lower", "weight": 1.0, "limit": None}},
    "combined": {"calories": {"direction": "lower", "weight": 1.0, "limit": 500},
                 "sugar_pdv": {"direction": "lower", "weight": 0.5, "limit": None},
                 "protein_pdv": {"direction": "higher", "weight": 0.5, "limit": None}},
}


class SwapEngine:
    """Loads the saved Task 3 models once and ranks swaps for any ingredient list."""

    def __init__(self, kind="mlp"):
        with open(MODELS / "swap_tables.pkl", "rb") as f:
            t = pickle.load(f)
        self.vocab, self.categories, self.candidates = t["vocab"], t["categories"], t["candidates"]
        self.idx = {w: i for i, w in enumerate(self.vocab)}
        self.C, self.swap_rate = t["C"], t["swap_rate"]
        wv = Word2Vec.load(str(MODELS / "ingredient_w2v.model")).wv
        E = (wv.vectors / np.linalg.norm(wv.vectors, axis=1, keepdims=True)).astype(np.float32)
        self.feats = Features(E, t["C"], len(self.categories))
        self.model = make_model(kind, self.feats.dim).to(DEVICE)
        self.model.load_state_dict(torch.load(MODELS / f"ctx_{kind}.pt", map_location=DEVICE))
        self.model.eval()

        with open(MODELS / "nutrition.pkl", "rb") as f:
            n = pickle.load(f)
        if n["kind"] == "ridge":
            self.reg = Regressor("ridge", n["ridge"])
        else:
            mlp = NutritionMLP(len(self.vocab)).to(DEVICE)
            mlp.load_state_dict(n["mlp_state"])
            self.reg = Regressor("mlp", mlp.eval())
        self.sigma = n["sigma"]
        self.emp = pd.read_parquet(MODELS / "empirical_effects.parquet")
        self.emp_lookup = {k: v for k, v in zip(self.emp.index, self.emp[NUTRIENTS].values)}
        self.nutrition = pd.read_parquet(MODELS / "recipe_nutrition.parquet")

    # ---- plausibility ----
    @torch.no_grad()
    def plausibility(self, ing_ids, cats, scorer="ctx"):
        """(len(ing_ids) x n_candidates) matrix: P(a is swapped) x P(b | a, recipe),
        the second factor a softmax over allowed b (or count share for freq)."""
        cand = self.candidates
        allowed = ~np.isin(cand, ing_ids)
        rate = self.swap_rate[ing_ids][:, None]
        if scorer == "freq":
            P = self.C[np.ix_(ing_ids, cand)] * allowed
            return rate * P / np.maximum(P.sum(1, keepdims=True), 1e-12)
        K, n = len(cand), len(ing_ids)
        E = self.feats.E
        ids = torch.tensor(ing_ids, device=DEVICE)
        ctx = (E[ids].sum(0, keepdim=True) - E[ids]) / (n - 1)
        hot = torch.zeros(len(self.categories), device=DEVICE)
        hot[[self.categories.index(c) for c in cats]] = 1
        c_t = torch.tensor(cand, device=DEVICE)
        x = self.feats.combine(ids.repeat_interleave(K), c_t.repeat(n),
                               ctx.repeat_interleave(K, dim=0), hot.expand(n * K, -1),
                               torch.zeros(n * K, device=DEVICE))
        s = self.model(x).view(n, K)
        s[:, torch.tensor(~allowed, device=DEVICE)] = -torch.inf
        return rate * torch.softmax(s, dim=1).cpu().numpy()

    # ---- nutrition effect ----
    def effects(self, ing_ids, a, b):
        """Per swap row: average of empirical and regression effect where both exist."""
        X = np.repeat(multi_hot([[self.vocab[i] for i in ing_ids]], self.idx).toarray(), len(a), 0)
        base = self.reg.predict(X[:1])
        X[np.arange(len(a)), a] = 0
        X[np.arange(len(b)), b] = 1
        reg = self.reg.predict(X) - base
        emp = np.array([self.emp_lookup.get((self.vocab[x], self.vocab[y]), np.full(7, np.nan))
                        for x, y in zip(a, b)])
        return np.where(np.isnan(emp), reg, (emp + reg) / 2), base[0]

    def gain(self, delta, targets):
        g = np.zeros(len(delta))
        for name, t in targets.items():
            s = -1 if t["direction"] == "lower" else 1
            g += t["weight"] * s * delta[:, NUTRIENTS.index(name)] / self.sigma[name]
        return g

    def within_limits(self, delta, base_values, targets):
        ok = np.ones(len(delta), dtype=bool)
        for name, t in targets.items():
            if t["limit"] is None:
                continue
            after = base_values[NUTRIENTS.index(name)] + delta[:, NUTRIENTS.index(name)]
            ok &= (after <= t["limit"]) if t["direction"] == "lower" else (after >= t["limit"])
        return ok

    def suggest(self, ing_ids, targets=None, top_k=5, cats=(), scorer="ctx",
                recipe_id=None, per_a=50, rank_by="product"):
        """Ranked swaps as dicts. targets=None ranks by plausibility only.
        Only each ingredient's per_a most plausible replacements are considered.
        rank_by: "product" (plausibility x gain), or "plausibility" / "gain" alone (ablations)."""
        ing_ids = np.asarray(ing_ids)
        cats = set(cats) | {TARGET_TO_CATEGORY[n] for n, t in (targets or {}).items()
                            if t["direction"] == "lower" and n in TARGET_TO_CATEGORY}
        cats = [c for c in cats if c in self.categories]
        P = self.plausibility(ing_ids, cats, scorer)
        ai = np.repeat(np.arange(len(ing_ids)), per_a)
        bj = np.argsort(-P, axis=1)[:, :per_a].ravel()
        keep = P[ai, bj] > 0
        ai, bj = ai[keep], bj[keep]
        a, b, plaus = ing_ids[ai], self.candidates[bj], P[ai, bj]
        if len(a) == 0:
            return []
        if not targets:
            order = np.argsort(-plaus)[:top_k]
            delta, _ = self.effects(ing_ids, a[order], b[order])
            return [self._row(a[i], b[i], plaus[i], d, None, plaus[i]) for i, d in zip(order, delta)]
        delta, predicted = self.effects(ing_ids, a, b)
        base_values = (self.nutrition.loc[recipe_id].values if recipe_id in self.nutrition.index
                       else predicted)
        g = self.gain(delta, targets)
        keep = (g > 0) & self.within_limits(delta, base_values, targets)
        score = np.where(keep, {"product": plaus * g, "plausibility": plaus, "gain": g}[rank_by], -np.inf)
        order = [i for i in np.argsort(-score)[:top_k] if keep[i]]
        return [self._row(a[i], b[i], plaus[i], delta[i], g[i], score[i]) for i in order]

    def _row(self, a, b, plaus, delta, gain, score):
        return {"ingredient_from": self.vocab[a], "ingredient_to": self.vocab[b],
                "plausibility": float(plaus),
                "effect": {n: float(v) for n, v in zip(NUTRIENTS, delta)},
                "gain": None if gain is None else float(gain), "score": float(score)}


def health_gain_eval(n_recipes=300):
    """Top-1 suggestion per held-out base recipe and profile: freq_swap vs ctx_mlp vs random.
    Reports mean gain (0 when nothing qualifies), share with a positive-gain swap, and the
    ctx model's plausibility of the chosen swap (a random swap can have big gain but be absurd)."""
    eng = SwapEngine("mlp")
    diffs = pd.read_parquet(PROCESSED / "task3_pair_diffs.parquet")
    bases = diffs.loc[diffs["split"] == "test", "base_recipe_id"].unique()
    bases = bases[np.isin(bases, eng.nutrition.index)]
    bases = np.random.default_rng(SEED).choice(bases, n_recipes, replace=False)
    from task3_swaps.pairs import load_recipes
    ings = load_recipes(("id", "ingredients")).set_index("id")["ingredients"]
    rng = np.random.default_rng(SEED)
    # Neutral plausibility check: swaps cooks actually made in held-out test pairs.
    sw = pd.read_parquet(PROCESSED / "task3_swaps.parquet")
    sw = sw[(sw["split"] == "test") & sw["method"].isin(["direct", "matched"])]
    real = set(zip(sw["ingredient_from"].map(eng.idx), sw["ingredient_to"].map(eng.idx)))

    rows, examples = [], []
    for pname, targets in PROFILES.items():
        ranked = {"freq_swap": ("freq", "product"), "ctx_mlp": ("ctx", "product"),
                  "ctx_mlp_plaus_only": ("ctx", "plausibility"), "ctx_mlp_gain_only": ("ctx", "gain")}
        res = {m: {"gain": [], "plaus": [], "real": []} for m in (*ranked, "random")}
        cats = [TARGET_TO_CATEGORY[n] for n, t in targets.items()
                if t["direction"] == "lower" and n in TARGET_TO_CATEGORY]
        for rid in bases:
            ing_ids = np.array([eng.idx[x] for x in ings[rid]])
            P_ctx = eng.plausibility(ing_ids, cats, "ctx")
            for m, (scorer, rank_by) in ranked.items():
                top = eng.suggest(ing_ids, targets, 1, scorer=scorer, recipe_id=rid, rank_by=rank_by)
                res[m]["gain"].append(top[0]["gain"] if top else 0.0)
                if top:
                    res[m]["real"].append((eng.idx[top[0]["ingredient_from"]],
                                           eng.idx[top[0]["ingredient_to"]]) in real)
                res[m]["plaus"].append(P_ctx[list(ing_ids).index(eng.idx[top[0]["ingredient_from"]]),
                                             list(eng.candidates).index(eng.idx[top[0]["ingredient_to"]])]
                                       if top else np.nan)
                if m == "ctx_mlp" and top and len(examples) < 40 and rng.random() < 0.05:
                    examples.append({"profile": pname, "recipe_id": rid, **top[0]})
            # random: uniform over allowed (a, b) with positive gain and within limits
            allowed = P_ctx > 0
            ai, bj = np.nonzero(allowed)
            pick = rng.choice(len(ai), min(200, len(ai)), replace=False)
            a, b = ing_ids[ai[pick]], eng.candidates[bj[pick]]
            delta, pred = eng.effects(ing_ids, a, b)
            base_values = eng.nutrition.loc[rid].values
            g = eng.gain(delta, targets)
            ok = np.flatnonzero((g > 0) & eng.within_limits(delta, base_values, targets))
            if len(ok):
                k = rng.choice(ok)
                res["random"]["gain"].append(g[k])
                res["random"]["plaus"].append(P_ctx[ai[pick[k]], bj[pick[k]]])
                res["random"]["real"].append((a[k], b[k]) in real)
            else:
                res["random"]["gain"].append(0.0)
                res["random"]["plaus"].append(np.nan)

        for m, r in res.items():
            g = np.array(r["gain"])
            p = np.array(r["plaus"], dtype=float)
            rl = np.array(r["real"], dtype=float)
            for metric, v, ci in (("mean_gain", g.mean(), bootstrap_ci(g)),
                                  ("share_positive", (g > 0).mean(), bootstrap_ci(g > 0)),
                                  ("real_swap_rate", rl.mean(), bootstrap_ci(rl)),
                                  ("mean_ctx_plausibility", np.nanmean(p), None)):
                log_result("task3", "health_gain", m, metric, v, ci=ci, n=len(g),
                           extra={"profile": pname})
            rows.append({"profile": pname, "model": m, "mean_gain": g.mean(),
                         "share_positive": (g > 0).mean(), "real_swap_rate": rl.mean(),
                         "mean_ctx_plausibility": np.nanmean(p)})
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "health_gain.csv", index=False)
    pd.DataFrame(examples).to_json(TABLES / "health_gain_examples.json", orient="records", indent=1)
    print(table.round(3).to_string())


if __name__ == "__main__":
    health_gain_eval()
