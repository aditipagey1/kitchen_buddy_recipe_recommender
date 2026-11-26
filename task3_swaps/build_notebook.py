"""RETIRED: generated the first draft of notebooks/shoumik_task3.ipynb. Do not rerun: it overwrites hand edits."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Task 3: Ingredient swaps and healthy variants

**Question:** given a recipe, which ingredient `a` could be replaced by which ingredient `b`, so that the swap is
something a real cook would do *and* it moves the recipe toward the user's nutrition targets?

`score(swap) = plausibility(a -> b | recipe) x gain(swap | user targets)`

Code lives in `task3_swaps/`. Heavy steps (pair diffs, training) were run with the scripts named in each section;
this notebook loads their saved outputs so it reads cleanly as HTML. Seeds: 258 for data, 258/259/260 for training.
""")

code("""
import sys; sys.path.append("..")
import json, pickle
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from gensim.models import Word2Vec
from task3_swaps.config import RAW, PROCESSED, INTERIM, MODELS, REPO
from task3_swaps.pairs import MATCH_SIM
T = REPO / "results/task3_tables"
pd.set_option("display.precision", 3); pd.set_option("display.max_colwidth", 60)
COLORS = {"freq_swap": "#8c8c8c", "pmi": "#bfbfbf", "ctx_logreg": "#6baed6", "ctx_mlp": "#08519c",
          "mean_nutrition": "#bfbfbf", "ridge": "#6baed6", "mlp": "#08519c", "random": "#fdae6b"}
""")

# ---------------- data ----------------
md("""
## 1. Data for Task 3

### Context
**Recipe Pairs** (Li et al., EMNLP 2022, from the SHARE paper) links a *base* recipe to a *target* recipe with a
similar name that satisfies a dietary category (vegan, low-sugar, ...). Version 1.5.0 has 6.9M pairs over 459K
Food.com recipes. Ingredient names are already normalized (lowercase, lemmatized).
**Food.com RAW_recipes** (Majumder et al., EMNLP 2019) supplies per-recipe nutrition, joined on recipe id.
""")
code("""
pairs = pd.read_parquet(RAW / "pairs.parquet", columns=["base", "target", "name_iou", "categories"])
recipes = pd.read_parquet(RAW / "recipes.parquet", columns=["id", "name", "ingredients"])
print(f"{len(pairs):,} pairs, {len(recipes):,} recipes, "
      f"{pairs.base.nunique():,} distinct bases, {pairs.target.nunique():,} distinct targets")
pairs.categories.value_counts().head(10).to_frame("pairs")
""")

md("""
### Discussion: most pairs are not swaps
Pairs were matched by recipe *name* similarity, so most base/target recipes differ by many ingredients.
The table counts removed vs added ingredients per pair (6 = six or more).
We keep **near pairs** (at most 3 removed and 3 added): beyond that the target is usually a different recipe.
""")
code("""
sizes = pd.read_csv(INTERIM / "pair_size_crosstab.csv", index_col=0)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(np.log10(sizes.values + 1), cmap="Blues")
ax.set_xticks(range(7), [*map(str, range(6)), "6+"]); ax.set_yticks(range(7), [*map(str, range(6)), "6+"])
ax.set_xlabel("ingredients added"); ax.set_ylabel("ingredients removed")
ax.set_title("Pairs by size of ingredient change (log10 count)")
ax.add_patch(plt.Rectangle((-0.5, -0.5), 4, 4, fill=False, ec="#d94801", lw=2))
plt.colorbar(im, ax=ax); plt.tight_layout(); plt.show()
diffs = pd.read_parquet(PROCESSED / "task3_pair_diffs.parquet")
print(f"near pairs kept: {len(diffs):,} ({len(diffs)/len(pairs):.1%} of all pairs)")
diffs.split.value_counts().to_frame("near pairs (split by base recipe)")
""")

md("""
### Aligning removed and added ingredients into swaps (`python -m task3_swaps.pairs`)
* **direct**: exactly 1 removed and 1 added: the swap is unambiguous ("clean pair").
* **matched**: otherwise, removed and added ingredients are paired by Hungarian matching on Word2Vec cosine
  similarity, keeping matches with similarity >= 0.3.
* leftovers become **removal** (`a -> none`) or **addition** (`none -> b`) operations, not used for swap prediction.

Word2Vec is trained on the ingredient lists of all 459K recipes (window 50 > longest list, so order does not matter).
""")
code("""
wv = Word2Vec.load(str(MODELS / "ingredient_w2v.model")).wv
pd.DataFrame({w: [x for x, _ in wv.most_similar(w, topn=5)]
              for w in ["butter", "sugar", "cream", "milk", "flour"]})
""")
code("""
swaps = pd.read_parquet(PROCESSED / "task3_swaps.parquet")
display(swaps.method.value_counts().to_frame("rows"))
real = swaps[swaps.method.isin(["direct", "matched"])]
real.groupby(["ingredient_from", "ingredient_to"]).size().sort_values(ascending=False).head(15).to_frame("pairs")
""")
code("""
fig, ax = plt.subplots(figsize=(6, 3))
for m, c in (("direct", "#08519c"), ("matched", "#6baed6")):
    ax.hist(real.loc[real.method == m, "sim"], bins=50, alpha=0.7, color=c, label=m, density=True)
ax.axvline(MATCH_SIM, color="#d94801", ls="--", label="match threshold")
ax.set_xlabel("Word2Vec cosine(a, b)"); ax.set_ylabel("density"); ax.set_title("Similarity of aligned swaps")
ax.legend(); plt.tight_layout(); plt.show()
""")
md("""
### Alignment quality (hand-labelled)
100 random direct/matched alignments (sampled at a loose 0.3 threshold) are in
`data/interim_task3/alignment_label_sample.csv`, `correct` = 1/0. Precision at each candidate threshold sets `MATCH_SIM`.
""")
code("""
lab = pd.read_csv(INTERIM / "alignment_label_sample.csv")
rows = []
for th in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]:
    kept = lab[(lab.method == "direct") | (lab.sim >= th)]
    rows.append({"threshold": th, "kept": len(kept), "precision": kept.correct.mean()})
display(pd.DataFrame(rows).set_index("threshold"))
print(f"MATCH_SIM = {MATCH_SIM}")
""")

# ---------------- modeling ----------------
md("""
## 2. Modeling

### Context: the swap-prediction problem
* **Input:** base recipe (its ingredient set), its target diet categories, and the ingredient `a` to replace.
* **Output:** a score for every candidate `b` (the 1,254 ingredients that are the target of >= 5 training swaps,
  minus the recipe's own ingredients). Ranking them gives the suggestion list.
* **Training signal:** swaps observed in training near pairs; counts are over unique (base, a, b).

| model | what it uses | analogy |
|---|---|---|
| `freq_swap` | count(a -> b) | cookbook index: same answer in every recipe |
| `pmi` | log P(a,b) / P(a)P(b), count >= 3, backing off to counts | favours distinctive pairings |
| `ctx_logreg` | logistic regression on the features below | |
| `ctx_mlp` | 2-layer MLP (128 units, dropout 0.2) on the same features | chef who reads the whole recipe |

Features: `[e_a, e_b, e_a*e_b, c, c*e_b, cos(a,b), log(1+count), pmi, diet categories]`, where `c` is the mean
embedding of the other ingredients in the recipe.
""")
md("""
### Discussion: negatives and leakage
Each training positive gets 10 negatives: 4 from `a`'s *real* replacements in other recipes, 3 from `a`'s embedding
neighbours, 3 random. Using only never-seen replacements would make `count(a->b) > 0` a perfect label, so the model
would learn nothing beyond the count table. For the same reason a positive's own (base, a, b) is removed from its
count features (leave-one-out). Pairs are split by base recipe (80/10/10), so no base recipe crosses splits.
Each scorer keeps the epoch with the best validation MRR; tuning never sees the test split.
""")
code("""
import inspect
from task3_swaps import swaps as S
print(inspect.getsource(S.Features))
""")
code("""
curves = pd.read_csv(T / "ctx_val_curves.csv")
fig, ax = plt.subplots(figsize=(6, 3.2))
for (m, s), g in curves.groupby(["model", "seed"]):
    ax.plot(g.epoch, g.val_mrr, color=COLORS["ctx_" + m], alpha=0.8, label=f"ctx_{m}" if s == 258 else None)
ax.set_xlabel("epoch"); ax.set_ylabel("validation MRR"); ax.set_title("Context scorers: validation MRR (3 seeds)")
ax.legend(); plt.tight_layout(); plt.show()
""")

md("""
### Context: nutrition effect of a swap (`python -m task3_swaps.nutrition`)
Nutrition is stored **per recipe** (7 values: calories, then % daily value of total fat, sugar, sodium, protein,
saturated fat, carbohydrates) and quantities are missing, so a swap's effect can only be estimated:
1. **empirical:** mean `nutrition(target) - nutrition(base)` over clean training pairs with that swap (>= 5 pairs);
2. **regression:** predict nutrition from the multi-hot ingredient vector (models fit on log1p values),
   effect = `f(x with a -> b) - f(x)`. Recipes in val/test pairs are held out of regression training.

The app averages the two where both exist. Gain standardizes each change by the nutrient's std across recipes:
`gain = sum_n weight_n * s_n * delta_n / sigma_n` (s = -1 for "lower", +1 for "higher");
swaps that break a hard limit are dropped, and only swaps with gain > 0 are shown.
""")
code("""
nut_meta = pickle.load(open(MODELS / "nutrition.pkl", "rb"))
print("outlier recipes dropped (top 0.5% of any nutrient):", nut_meta["n_outliers_dropped"])
print("column-order check, calories vs 9*fat_g + 4*carb_g + 4*protein_g:", nut_meta["calorie_check"])
print("regressor used for swap effects:", nut_meta["kind"])
""")

# ---------------- evaluation ----------------
md("""
## 3. Evaluation

### Context: metrics
* **Swap prediction:** for each held-out (base, diet, a, true b), rank all candidates. HR@k and MRR, because the app
  shows a short ranked list; the rank is *filtered* (the query's other correct b's are removed). Precision/recall@10
  per (base, diet, a) against all its true b's. 95% bootstrap CIs over test rows; context models averaged over 3 seeds.
* **Nutrition regression:** MSE and R-squared per nutrient vs predicting the training mean.
* **Effect validation:** on held-out *clean* pairs, does the predicted change have the right sign, and how well does
  it correlate with the real change?
* **Health gain:** for 300 held-out recipes and 5 user profiles, the top-1 suggestion's gain, the share of recipes that
  get a positive-gain swap, and the **real swap rate**: whether the chosen a -> b was made by cooks in held-out test
  pairs (neutral to both models; the context model's own plausibility would favour itself).
""")
code("""
sp = pd.read_csv(T / "swap_pred.csv")
order = ["freq_swap", "pmi", "ctx_logreg", "ctx_mlp"]
wide = sp.pivot(index="model", columns="metric", values="value").loc[order]
wide[["hr@1", "hr@5", "hr@10", "mrr", "precision@10", "recall@10"]]
""")
code("""
fig, ax = plt.subplots(figsize=(7, 3.5))
mets = ["hr@1", "hr@5", "hr@10", "mrr"]
w = 0.2
for i, m in enumerate(order):
    d = sp[sp.model == m].set_index("metric").loc[mets]
    ax.bar(np.arange(4) + (i - 1.5) * w, d.value, w, yerr=[d.value - d.ci_lo, d.ci_hi - d.value],
           color=COLORS[m], label=m, capsize=2)
ax.set_xticks(range(4), mets); ax.set_ylabel("test score"); ax.set_title("Swap prediction (95% bootstrap CI)")
ax.legend(ncol=4, fontsize=8, loc="upper left"); plt.tight_layout(); plt.show()
""")
code("""
bd = pd.read_csv(T / "swap_pred_breakdown.csv")
bd.pivot_table(index=["by", "group", "n"], columns="model", values="mrr")[order]
""")
md("### Ablations: ctx_mlp with one feature block removed")
code("""
ab = pd.concat([sp[sp.model == "ctx_mlp"], pd.read_csv(T / "swap_pred_ablation.csv")])
ab[ab.metric.isin(["hr@1", "hr@10", "mrr"])].pivot(index="model", columns="metric", values="value")
""")
md("### Nutrition regression and effect validation")
code("""
nr = pd.read_csv(T / "nutrition_reg.csv")
nr.pivot(index="nutrient", columns="model", values=["r2", "r2_log"])
""")
code("""
ev = pd.read_csv(T / "effect_validation.csv")
ev.pivot(index="nutrient", columns="method", values=["sign_agreement", "corr", "n"])
""")
md("### Health gain by user profile")
code("""
hg = pd.read_csv(T / "health_gain.csv")
hg.pivot(index="profile", columns="model", values=["mean_gain", "share_positive", "real_swap_rate"])
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
profiles = hg.profile.unique()
for ax, met in zip(axes, ["mean_gain", "real_swap_rate"]):
    for i, m in enumerate(["freq_swap", "ctx_mlp", "random"]):
        d = hg[hg.model == m].set_index("profile").loc[profiles]
        ax.bar(np.arange(len(profiles)) + (i - 1) * 0.27, d[met], 0.27, color=COLORS[m], label=m)
    ax.set_xticks(range(len(profiles)), profiles, rotation=20); ax.set_title(met)
axes[0].legend(); plt.tight_layout(); plt.show()
""")
md("### Worked examples")
code("""
from task3_swaps.api import suggest_swaps
from task3_swaps.gain import PROFILES
names = recipes.set_index("id")["name"]
ex = pd.read_json(T / "health_gain_examples.json")
for prof in ex.profile.unique():
    rid = int(ex[ex.profile == prof].recipe_id.iloc[0])
    print(f"--- {prof}: {names[rid]} (id {rid})")
    for s in suggest_swaps(rid, PROFILES[prof], top_k=3):
        eff = {k: round(v, 1) for k, v in s["effect"].items() if k in PROFILES[prof]}
        print(f"   {s['ingredient_from']:>20} -> {s['ingredient_to']:<20} plaus={s['plausibility']:.3f} "
              f"gain={s['gain']:.2f} effect={eff}")
""")
code("""
# Plausibility only (no targets), with and without a diet context
rid = int(recipes[recipes.name == "grilled garlic cheese grits"].id.iloc[0])
for diet in (None, ["vegan"]):
    print("diet:", diet)
    for s in suggest_swaps(rid, None, top_k=4, diet=diet):
        print(f"   {s['ingredient_from']:>12} -> {s['ingredient_to']:<20} plaus={s['plausibility']:.3f}")
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/shoumik_task3.ipynb")
print("written")
