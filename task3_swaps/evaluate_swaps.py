"""Step 7: evaluate swap prediction for freq_swap, pmi and the context scorers.

Writes results to results/results.jsonl and tables to results/task3_tables/.
"""
import pickle

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec

from shared.metrics import bootstrap_ci, set_precision_recall_at_k
from shared.results import log_result
from task3_swaps.config import MODELS, REPO, SEED, TRAIN_SEEDS
from task3_swaps.pairs import load_recipes
from task3_swaps.swaps import (SwapData, ctx_scorer, freq_scores, pmi_scores, rank_rows,
                               swap_rate, train_ctx)

TABLES = REPO / "results/task3_tables"
KS = (1, 5, 10)


def row_metrics(ranks):
    m = {f"hr@{k}": (ranks <= k).astype(float) for k in KS}
    m["mrr"] = 1.0 / ranks
    return m


def set_metrics(data, q, score_fn, k=10):
    """Precision/recall@k per query (base, categories, a) against all its true b's."""
    qq = q.drop_duplicates(["base_recipe_id", "cats", "a"])
    sc = score_fn(data, qq)
    top = np.argsort(-sc, axis=1)[:, :k]
    pr = [set_precision_recall_at_k([t], [tb], k) for t, tb in zip(top, qq["true_bs"])]
    return np.array([p for p, _ in pr]), np.array([r for _, r in pr])


def summarise(model, per_row, q, prec, rec, seeds=None):
    """Logs one row per metric; ctx models are averaged over `seeds` per test row first."""
    rows = []
    for metric, v in per_row.items():
        ci = bootstrap_ci(v)
        log_result("task3", "swap_pred", model, metric, v.mean(), ci=ci, n=len(v), extra={"seeds": seeds})
        rows.append({"model": model, "metric": metric, "value": v.mean(), "ci_lo": ci[0], "ci_hi": ci[1]})
    for metric, v in (("precision@10", prec), ("recall@10", rec)):
        ci = bootstrap_ci(v)
        log_result("task3", "swap_pred", model, metric, v.mean(), ci=ci, n=len(v), extra={"seeds": seeds})
        rows.append({"model": model, "metric": metric, "value": v.mean(), "ci_lo": ci[0], "ci_hi": ci[1]})
    return rows


def breakdown(model, per_row, q):
    """HR@10 and MRR by how common `a` is as a swap source, and by swap type."""
    bucket = pd.cut(q["a_count"], [-1, 20, 200, np.inf], labels=["rare", "medium", "common"])
    out = []
    for name, groups in (("a_frequency", bucket), ("method", q["method"])):
        for g in groups.dropna().unique():
            m = (groups == g).values
            out.append({"model": model, "by": name, "group": g, "n": int(m.sum()),
                        "hr@10": per_row["hr@10"][m].mean(), "mrr": per_row["mrr"][m].mean()})
    return out


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    recipes = load_recipes()
    wv = Word2Vec.load(str(MODELS / "ingredient_w2v.model")).wv
    data = SwapData(wv, recipes)
    test_q = data.queries["test"]
    val_q = data.queries["val"].sample(min(5000, len(data.queries["val"])), random_state=SEED)
    print("train swaps", len(data.train), "| candidates", len(data.candidates),
          "| val rows", len(data.queries["val"]), "| test rows", len(test_q))

    summary, parts = [], []
    for name, fn in (("freq_swap", freq_scores), ("pmi", pmi_scores)):
        per_row = row_metrics(rank_rows(data, test_q, fn))
        prec, rec = set_metrics(data, test_q, fn)
        summary += summarise(name, per_row, test_q, prec, rec)
        parts += breakdown(name, per_row, test_q)
        print(name, {k: round(v.mean(), 4) for k, v in per_row.items()})

    histories = {}
    for kind in ("logreg", "mlp"):
        ranks_by_seed, precs, recs = [], [], []
        for seed in TRAIN_SEEDS:
            feats, model, hist = train_ctx(data, kind, seed, val_q)
            histories[(kind, seed)] = hist
            fn = ctx_scorer(feats, model)
            ranks_by_seed.append(rank_rows(data, test_q, fn))
            p, r = set_metrics(data, test_q, fn)
            precs.append(p)
            recs.append(r)
            if seed == SEED:
                torch.save(model.state_dict(), MODELS / f"ctx_{kind}.pt")
            print(kind, seed, "val mrr by epoch", np.round(hist, 4))
        # Per-row metrics averaged over seeds; CIs bootstrap over test rows.
        per_row = {f"hr@{k}": np.mean([(r <= k) for r in ranks_by_seed], axis=0) for k in KS}
        per_row["mrr"] = np.mean([1.0 / r for r in ranks_by_seed], axis=0)
        name = f"ctx_{kind}"
        summary += summarise(name, per_row, test_q, np.mean(precs, 0), np.mean(recs, 0),
                             seeds=TRAIN_SEEDS)
        parts += breakdown(name, per_row, test_q)
        print(name, {k: round(v.mean(), 4) for k, v in per_row.items()})

    # Ablations: ctx_mlp with one feature block removed, same seeds and test rows.
    ablation = []
    for drop in ("cats", "counts", "context"):
        ranks_by_seed = [rank_rows(data, test_q, ctx_scorer(*train_ctx(data, "mlp", seed, val_q,
                                                                        drop=(drop,))[:2]))
                         for seed in TRAIN_SEEDS]
        per_row = {f"hr@{k}": np.mean([(r <= k) for r in ranks_by_seed], axis=0) for k in KS}
        per_row["mrr"] = np.mean([1.0 / r for r in ranks_by_seed], axis=0)
        name = f"ctx_mlp_no_{drop}"
        for metric, v in per_row.items():
            ci = bootstrap_ci(v)
            log_result("task3", "swap_pred_ablation", name, metric, v.mean(), ci=ci, n=len(v),
                       extra={"seeds": TRAIN_SEEDS})
            ablation.append({"model": name, "metric": metric, "value": v.mean(),
                             "ci_lo": ci[0], "ci_hi": ci[1]})
        print(name, {k: round(v.mean(), 4) for k, v in per_row.items()})
    pd.DataFrame(ablation).to_csv(TABLES / "swap_pred_ablation.csv", index=False)

    pd.DataFrame(summary).to_csv(TABLES / "swap_pred.csv", index=False)
    pd.DataFrame(parts).to_csv(TABLES / "swap_pred_breakdown.csv", index=False)
    pd.DataFrame([{"model": k, "seed": s, "epoch": e + 1, "val_mrr": v}
                  for (k, s), h in histories.items() for e, v in enumerate(h)]
                 ).to_csv(TABLES / "ctx_val_curves.csv", index=False)
    with open(MODELS / "swap_tables.pkl", "wb") as f:
        pickle.dump({"vocab": data.vocab, "C": data.C, "categories": data.categories,
                     "candidates": data.candidates, "swap_rate": swap_rate(data)}, f)


if __name__ == "__main__":
    main()
