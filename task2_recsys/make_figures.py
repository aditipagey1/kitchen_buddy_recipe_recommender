"""Precompute everything the notebook plots, so the notebook itself stays fast and runs top to bottom.

    python -m task2_recsys.make_figures      -> results/task2_figures.json

Holds: HR@k curves for k = 1..50, per-bucket metrics, and the genre-variety check.
Training curves are already saved per seed by `run_experiments final`.
"""

import itertools
import json

import numpy as np
import torch

from shared.metrics import per_query_ndcg
from task2_recsys.artifacts import APP_ALPHA, APP_EMB_WEIGHT, APP_NUT_WEIGHT, APP_TOP_M
from task2_recsys.config import MODELS_DIR, TrainConfig, get_device
from task2_recsys.data import load_content_features, load_task2
from task2_recsys.evaluate import evaluate_cold, evaluate_warm
from task2_recsys.hybrid import Blend
from task2_recsys.models import ContentProfile, MaxSimContent, Popularity
from task2_recsys.run_experiments import (RESULTS, SEEDS, cold_halves, make_bpr, make_content,
                                          personalization, VAL_USERS)

KS = list(range(1, 51))
GENRES = {"italian pasta": "spaghetti", "indian curry": "chicken curry", "dessert cake": "chocolate cake",
          "breakfast": "pancake", "lentil soup": "lentil soup", "mexican": "taco",
          "asian stir fry": "stir fry", "bbq grill": "grilled steak", "seafood": "salmon"}


def main():
    d = load_task2()
    f = load_content_features(d.n_items)
    dev = get_device()
    _, half_b, rng = cold_halves(d)
    val_users = np.sort(rng.choice(d.n_users, VAL_USERS, replace=False))

    def load(name, seed):
        m = (make_bpr(d) if name == "bpr" else make_content(d, f))(TrainConfig(k=16)).to(dev)
        m.load_state_dict(torch.load(MODELS_DIR / f"{name}_seed{seed}.pt", map_location=dev))
        return m.eval()

    content = MaxSimContent(d, f, m=APP_TOP_M, nut_weight=APP_NUT_WEIGHT)
    content.X = ContentProfile(d, f, nut_weight=APP_NUT_WEIGHT, emb_weight=APP_EMB_WEIGHT).X
    final = Blend([(Popularity(d.item_pop, log=True), 1.0), (content, APP_ALPHA)])

    out = {"ks": KS, "hr_warm": {}, "hr_cold": {}, "buckets": {}, "personalization": {}}

    def add(name, warm_ranks, cold_ranks, warm_res=None):
        out["hr_warm"][name] = [float((warm_ranks <= k).mean()) for k in KS]
        out["hr_cold"][name] = [float((cold_ranks <= k).mean()) for k in KS]
        if warm_res is not None:
            b = d.user_bucket[warm_res["users"]]
            out["buckets"][name] = {g: {"hr@10": float((warm_res["ranks"][b == g] <= 10).mean()),
                                        "ndcg@10": float(per_query_ndcg(warm_res["ranks"][b == g], 10).mean()),
                                        "n": int((b == g).sum())} for g in ("light", "medium", "heavy")}

    print("popularity...", flush=True)
    pop = Popularity(d.item_pop)
    w = evaluate_warm(pop, d, "test"); c = evaluate_cold(pop, d, idx=half_b)
    add("popularity", w["ranks"], c["ranks"], w)
    out["personalization"]["popularity"] = personalization(pop, d, val_users[:500])

    for name in ("bpr", "bpr_content"):
        print(f"{name} (3 seeds)...", flush=True)
        wr, cr, bk = [], [], []
        for s in SEEDS:
            m = load(name, s)
            w = evaluate_warm(m, d, "test"); c = evaluate_cold(m, d, idx=half_b)
            wr.append([float((w["ranks"] <= k).mean()) for k in KS])
            cr.append([float((c["ranks"] <= k).mean()) for k in KS])
            b = d.user_bucket[w["users"]]
            bk.append({g: (float((w["ranks"][b == g] <= 10).mean()),
                           float(per_query_ndcg(w["ranks"][b == g], 10).mean()), int((b == g).sum()))
                       for g in ("light", "medium", "heavy")})
        out["hr_warm"][name] = np.mean(wr, axis=0).tolist()
        out["hr_cold"][name] = np.mean(cr, axis=0).tolist()
        out["buckets"][name] = {g: {"hr@10": float(np.mean([x[g][0] for x in bk])),
                                    "ndcg@10": float(np.mean([x[g][1] for x in bk])),
                                    "n": bk[0][g][2]} for g in ("light", "medium", "heavy")}
        out["personalization"][name] = personalization(load(name, 1), d, val_users[:500])

    # The final model scores each user against every item one user at a time, so its warm pass uses a
    # 4,000-user sample (noted in the notebook); cold uses all of half B.
    print("final model (warm on a 4,000-user sample)...", flush=True)
    w = evaluate_warm(final, d, "test", users=val_users)
    c = evaluate_cold(final, d, idx=half_b)
    out["final_warm_users"] = int(len(val_users))
    add("final", w["ranks"], c["ranks"], w)
    out["personalization"]["final"] = personalization(final, d, val_users[:500])

    print("genre variety...", flush=True)
    from task2_recsys.api import _load, recommend_similar
    st = _load()
    sets = {}
    for label, kw in GENRES.items():
        liked = [int(r) for r, nm in zip(st["recipe_ids"], st["names"]) if kw in nm.lower()][:2]
        if len(liked) < 2:
            continue
        recs = recommend_similar(liked, top_k=5)
        sets[label] = {"liked": [st["names"][st["rid_to_idx"][i]] for i in liked],
                       "recs": [{"name": r["name"], "shared": r["shared_ingredients"][:3]} for r in recs],
                       "ids": [r["recipe_id"] for r in recs]}
    pairs = list(itertools.combinations(sets, 2))
    out["genres"] = {"cases": sets,
                     "mean_overlap": float(np.mean([len(set(sets[a]["ids"]) & set(sets[b]["ids"])) for a, b in pairs])),
                     "n_pairs": len(pairs)}

    json.dump(out, open(RESULTS / "task2_figures.json", "w"))
    print(f"wrote {RESULTS / 'task2_figures.json'}")


if __name__ == "__main__":
    main()
