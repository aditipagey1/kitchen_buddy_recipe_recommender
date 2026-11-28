"""Relaxed-relevance warm evaluation for Task 2.

    python -m task2_recsys.relaxed_eval                 # 4,000-user sample -> results/task2_relaxed_eval.json
    python -m task2_recsys.relaxed_eval --users 16021   # every user (slow: the blend scores one user at a time)

In two sentences: two recipes are treated as THE SAME DISH when the Jaccard
overlap of their name tokens (filler words dropped) is at least 0.7, and the
warm leave-one-out hit rate is recomputed so that a recommendation of any
same-dish recipe counts as a hit instead of only the one held-out recipe.
Everything else - masking, split, tie breaking, users, models - is the existing
warm protocol, so the strict and relaxed columns are directly comparable.

WHY
---
The warm protocol is leave-one-out by time with exactly ONE relevant item, so a
recommendation that is a near-duplicate of the held-out recipe scores zero: held
out "soft batch chocolate chip cookies", recommended "ooey gooey chewy chocolate
chip cookies" counts as a miss. Warm HR@10 is 0.0239 (popularity), 0.0221 (bpr),
0.0222 (bpr_content). The hypothesis tested here: the metric is too strict, and
under a relaxed definition of relevance the ranking models look better and may
separate from popularity differently.

THE CIRCULARITY CONSTRAINT (why relevance comes from NAMES)
-----------------------------------------------------------
Our Task 2 models rank with core ingredient ids, tag ids, nutrition and minutes.
If "same dish" were defined by ingredient or tag similarity, the content models
would win **by construction** and the result would mean nothing: we would be
grading the models with their own features. Recipe names are the one rich signal
no Task 2 model reads (names are only used by the app for display), so the
relevance rule is built from names alone.

CAVEAT, STATED PLAINLY AND NOT HIDDEN
-------------------------------------
Names are independent of the model inputs, BUT name tokens correlate with
ingredients: "chocolate chip cookies" literally contains two ingredient words.
So a name-based relevance rule still mildly favours content-based models. This
reduces circularity, it does not remove it, and no number below should be read
as a bias-free comparison.

`data/processed/pairs.parquet` (RecipePairs) was considered as a second,
independent source. Its coverage of the Task 2 catalogue is reported as a sanity
line in the output but it is not evaluated: see `pairs_coverage` in the JSON.

PROTOCOL
--------
Identical to `task2_recsys.evaluate.evaluate_warm` on the test split: score every
item, mask the user's train positives, the validation item and all cold items,
break ties uniformly at random with seed 258. The only change is what counts as
a hit.

  strict    HR@k = 1 if the held-out item h is in the top k.
  relaxed   A(h) = {h} u {items in the same dish category as h}, restricted to
            candidates the mask allows. HR@k = 1 if ANY member of A(h) is in the
            top k.

Read the mean acceptance-set size before reading the scores: a looser category
rule raises relaxed HR trivially, so the size is part of the result.
"""

import argparse
import json
import re
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from data_pipeline.paths import PROCESSED_DIR
from shared.metrics import bootstrap_ci, paired_bootstrap_ci
from task2_recsys.artifacts import APP_ALPHA, APP_EMB_WEIGHT, APP_NUT_WEIGHT, APP_TOP_M
from task2_recsys.config import HR_KS, MODELS_DIR, SEED, TrainConfig, get_device
from task2_recsys.data import load_content_features, load_task2
from task2_recsys.evaluate import _warm_mask_batch
from task2_recsys.hybrid import Blend
from task2_recsys.models import ContentProfile, MaxSimContent, Popularity
from task2_recsys.run_experiments import RESULTS, SEEDS, cold_halves, make_bpr, make_content
from task2_recsys.tune import VAL_USERS

# Filler dropped before the Jaccard: articles, prepositions, possessives, and the
# self-praise / convenience words Food.com titles are full of ("best ever", "easy",
# "homemade"). Diet words ("low", "fat", "free", "light") are deliberately KEPT:
# dropping them would make "low fat brownies" the same dish as "brownies", which
# loosens the rule, and we prefer the strict side everywhere.
FILLER = set("""and with the a an s of or in for to on my your style easy best quick simple
homemade recipe recipes ever favorite favourite make made own good great delicious yummy perfect
real authentic classic super ultimate amazing awesome better than it is you me not no all from by
at that this these those""".split())

NAME_TAU = 0.70                   # same dish iff name-token Jaccard >= this
TAU_GRID = (0.5, 0.6, 0.7, 0.8)   # reported as a sensitivity check, with examples
TOPK = max(HR_KS)                 # 50


def name_table():
    """(item_idx-ordered) recipe ids, names and name-token sets for the 37,851 Task 2 items."""
    r = pd.read_parquet(PROCESSED_DIR / "recipes.parquet", columns=["recipe_id", "item_idx", "name"])
    r = r[r["item_idx"].notna()].copy()
    r["item_idx"] = r["item_idx"].astype(int)
    r = r.sort_values("item_idx")
    assert (r["item_idx"].to_numpy() == np.arange(len(r))).all(), "item_idx must be 0..n-1"
    names = r["name"].astype(str).tolist()
    return r["recipe_id"].astype(int).to_numpy(), names, [tokens(n) for n in names]


def tokens(name: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", name.lower())
            if len(t) > 1 and not t.isdigit() and t not in FILLER}


def token_matrix(toks):
    """(n_items x vocab) binary csr of name tokens, plus each item's token count."""
    vocab, rows, cols = {}, [], []
    for i, ts in enumerate(toks):
        for t in ts:
            rows.append(i)
            cols.append(vocab.setdefault(t, len(vocab)))
    X = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                      shape=(len(toks), len(vocab)))
    return X, np.asarray(X.sum(1)).ravel()


def jaccard_rows(X, sizes, rows, floor=0.35, block=512):
    """{row: {col: jaccard}} for the given rows, keeping jaccard >= floor (self excluded).

    Only the held-out items need rows, so this is ~3k x 37,851 and not all pairs.
    """
    out = {int(r): {} for r in rows}
    rows = np.asarray(rows)
    for s in range(0, len(rows), block):
        sel = rows[s:s + block]
        co = (X[sel] @ X.T).tocoo()
        inter = co.data
        union = sizes[sel][co.row] + sizes[co.col] - inter
        j = inter / np.maximum(union, 1e-9)
        keep = (j >= floor) & (sel[co.row] != co.col)
        for ri, ci, jv in zip(sel[co.row][keep], co.col[keep], j[keep]):
            out[int(ri)][int(ci)] = float(jv)
    return out


def pairs_coverage(recipe_ids) -> dict:
    """Sanity line only: how much of the Task 2 catalogue pairs.parquet could ever speak about."""
    idx = set(int(r) for r in recipe_ids)
    p = pd.read_parquet(PROCESSED_DIR / "pairs.parquet",
                        columns=["base_recipe_id", "target_recipe_id"])
    b, t = p["base_recipe_id"].to_numpy(), p["target_recipe_id"].to_numpy()
    in_pairs = len({int(x) for x in np.concatenate([b, t])} & idx)
    both = np.isin(b, list(idx)) & np.isin(t, list(idx))
    n = len(recipe_ids)
    return {"task2_items": n, "pair_rows": int(len(p)),
            "task2_items_appearing_in_pairs_at_all": in_pairs,
            "task2_items_appearing_in_pairs_at_all_share": in_pairs / n,
            "pair_rows_with_both_ends_in_task2": int(both.sum()),
            "note": "not evaluated; only 0.3% of the 6.9M pair rows link two Task 2 items"}


# --- scoring -----------------------------------------------------------------

@torch.no_grad()
def rank_pass(model, data, users, members, batch_size=256, seed=SEED, topk=TOPK):
    """One masked scoring pass over `users` on the TEST split.

    Masking and random tie breaking are the warm protocol's (`evaluate_warm`):
    train positives, the validation item and cold items are excluded, and equal
    scores are ordered uniformly at random with `seed`.

    members: {held-out item: np.array of same-dish items}

    Returns per-user arrays: the strict rank of the held-out item, the best
    (smallest) rank over the allowed members of the acceptance set, which member
    achieved it, the allowed acceptance-set size, and the top-`topk` list.
    """
    rng = np.random.default_rng(seed)
    target = data.test_item
    n_items = data.n_items
    out = {"users": np.asarray(users),
           "strict_rank": np.zeros(len(users), dtype=np.int64),
           "relaxed_rank": np.zeros(len(users), dtype=np.int64),
           "credited": np.full(len(users), -1, dtype=np.int64),
           "acc_size": np.zeros(len(users), dtype=np.int64),
           "top": np.zeros((len(users), topk), dtype=np.int64)}
    row = 0
    for start in range(0, len(users), batch_size):
        u = np.asarray(users[start:start + batch_size])
        sc = np.array(model.score_all(torch.as_tensor(u, device=model.device)).float().cpu().numpy(),
                      dtype=np.float64)                  # copy: Popularity returns one shared row
        mask = _warm_mask_batch(data, u, "test")
        sc[mask] = -np.inf
        for r in range(len(u)):
            h = int(target[u[r]])
            key = rng.random(n_items)                    # uniform random tie breaking
            order = np.lexsort((key, -sc[r]))
            pos = np.empty(n_items, dtype=np.int64)
            pos[order] = np.arange(1, n_items + 1)
            m = members.get(h, np.empty(0, dtype=int))
            m = m[~mask[r][m]] if len(m) else m          # a masked member can never be recommended
            cand = np.concatenate([[h], m]).astype(int)
            ranks = pos[cand]
            k = int(np.argmin(ranks))
            out["strict_rank"][row] = pos[h]
            out["relaxed_rank"][row] = ranks[k]
            out["credited"][row] = cand[k]
            out["acc_size"][row] = len(cand)
            out["top"][row] = order[:topk]
            row += 1
    return out


# --- reporting ---------------------------------------------------------------

def per_user_metrics(res, ks=HR_KS) -> dict:
    m = {f"strict_hr@{k}": (res["strict_rank"] <= k).astype(float) for k in ks}
    m.update({f"relaxed_hr@{k}": (res["relaxed_rank"] <= k).astype(float) for k in ks})
    m["acceptance_set_size"] = res["acc_size"].astype(float)
    return m


def summarize(per_user) -> dict:
    return {k: {"value": float(v.mean()), "ci": list(bootstrap_ci(v))} for k, v in per_user.items()}


def mean_over_seeds(runs) -> dict:
    return {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}


def threshold_report(jac, held, names, X, sizes) -> dict:
    """Acceptance-set size and example accepted / rejected pairs at several thresholds."""
    rng = np.random.default_rng(SEED)
    out = {}
    for tau in TAU_GRID:
        acc = [np.array([j for j, v in jac[int(h)].items() if v >= tau]) for h in held]
        size = np.array([1 + len(a) for a in acc])
        flat = [(int(h), int(j)) for h, a in zip(held, acc) for j in a]
        pick = rng.choice(len(flat), min(6, len(flat)), replace=False) if flat else []
        near = [(int(h), int(j), v) for h in held[:600].tolist()
                for j, v in jac[int(h)].items() if tau - 0.15 <= v < tau]
        out[str(tau)] = {
            "mean_acceptance_size": float(size.mean()),
            "median_acceptance_size": float(np.median(size)),
            "share_of_held_out_items_with_any_partner": float((size > 1).mean()),
            "accepted_examples": [f"{names[a]}  <->  {names[b]}  (J={jac[a][b]:.2f})"
                                  for a, b in (flat[p] for p in pick)],
            "rejected_just_below": [f"{names[a]}  <->  {names[b]}  (J={v:.2f})"
                                    for a, b, v in near[:6]]}
    return out


def main(n_users=VAL_USERS, out_path=None, seeds=SEEDS):
    t0 = time.time()
    d = load_task2()
    f = load_content_features(d.n_items)
    dev = get_device()
    recipe_ids, names, toks = name_table()
    X, sizes = token_matrix(toks)

    # The user sample is drawn exactly as make_figures.py draws it, so this runs on the
    # same users as the shipped warm figures.
    _, _, rng = cold_halves(d)
    users = np.sort(rng.choice(d.n_users, VAL_USERS, replace=False))
    if n_users != VAL_USERS:
        users = np.arange(d.n_users) if n_users >= d.n_users else users[:n_users]
    held = np.unique(d.test_item[users])
    print(f"{len(users):,} users, {len(held):,} distinct held-out items", flush=True)

    jac = jaccard_rows(X, sizes, held)
    members = {int(h): np.array([j for j, v in jac[int(h)].items() if v >= NAME_TAU], dtype=int)
               for h in held}
    cov = pairs_coverage(recipe_ids)
    print("pairs.parquet coverage (sanity line only):", json.dumps(cov), flush=True)

    def load(name, seed):
        m = (make_bpr(d) if name == "bpr" else make_content(d, f))(TrainConfig(k=16)).to(dev)
        m.load_state_dict(torch.load(MODELS_DIR / f"{name}_seed{seed}.pt", map_location=dev))
        return m.eval()

    content = MaxSimContent(d, f, m=APP_TOP_M, nut_weight=APP_NUT_WEIGHT)
    content.X = ContentProfile(d, f, nut_weight=APP_NUT_WEIGHT, emb_weight=APP_EMB_WEIGHT).X
    blend = Blend([(Popularity(d.item_pop, log=True), 1.0), (content, APP_ALPHA)])

    per_user, raw = {}, {}
    print("popularity...", flush=True)
    raw["popularity"] = rank_pass(Popularity(d.item_pop), d, users, members)
    per_user["popularity"] = per_user_metrics(raw["popularity"])
    for name in ("bpr", "bpr_content"):
        print(f"{name} ({len(seeds)} seeds)...", flush=True)
        runs = [rank_pass(load(name, s), d, users, members) for s in seeds]
        raw[name] = runs[0]                               # examples come from seed 1
        per_user[name] = mean_over_seeds([per_user_metrics(r) for r in runs])
    print("blend (log-popularity + alpha * content)...", flush=True)
    raw["blend"] = rank_pass(blend, d, users, members)
    per_user["blend"] = per_user_metrics(raw["blend"])

    out = {
        "protocol": {"split": "test", "relevance": f"name-token Jaccard >= {NAME_TAU}",
                     "masking": "train positives + validation item + cold items",
                     "tie_breaking": f"uniform random, seed {SEED}",
                     "n_users": int(len(users)),
                     "user_sample": ("the make_figures 4,000-user sample"
                                     if len(users) == VAL_USERS else "custom"),
                     "seeds": list(seeds), "filler_tokens": sorted(FILLER),
                     "blend": {"alpha": APP_ALPHA, "nut_weight": APP_NUT_WEIGHT,
                               "emb_weight": APP_EMB_WEIGHT, "top_m": APP_TOP_M, "pop": "log1p"},
                     "caveat": "recipe names are never seen by any Task 2 model, but name tokens "
                               "correlate with ingredients, so this rule still mildly favours "
                               "content-based models"},
        "pairs_coverage": cov,
        "thresholds": threshold_report(jac, held, names, X, sizes),
        "models": {m: summarize(v) for m, v in per_user.items()},
        "paired_vs_popularity": {}, "examples": {}}

    for model in ("bpr", "bpr_content", "blend"):
        out["paired_vs_popularity"][model] = {}
        for met in ("strict_hr@10", "relaxed_hr@10"):
            a, b = per_user[model][met], per_user["popularity"][met]
            lo, hi = paired_bootstrap_ci(a, b)
            out["paired_vs_popularity"][model][met] = {
                "diff": float(a.mean() - b.mean()), "ci": [lo, hi],
                "excludes_zero": bool(lo > 0 or hi < 0)}

    for model in ("popularity", "bpr_content", "blend"):
        r, ex = raw[model], []
        for row in np.flatnonzero((r["strict_rank"] > 10) & (r["relaxed_rank"] <= 10)):
            h, c = int(d.test_item[r["users"][row]]), int(r["credited"][row])
            if h == c:
                continue
            ex.append(f"held out: {names[h]} | credited recommendation: {names[c]} "
                      f"(rank {int(r['relaxed_rank'][row])}, name Jaccard {jac[h][c]:.2f})")
            if len(ex) == 5:
                break
        out["examples"][model] = ex

    out_path = out_path or (RESULTS / "task2_relaxed_eval.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"wrote {out_path} in {time.time() - t0:.0f}s")
    return out


def print_table(out):
    models = list(out["models"])
    rows = ([f"strict_hr@{k}" for k in HR_KS] + [f"relaxed_hr@{k}" for k in HR_KS]
            + ["acceptance_set_size"])
    print(f"\n{'metric':<22}" + "".join(f"{m:>14}" for m in models))
    for met in rows:
        print(f"{met:<22}" + "".join(f"{out['models'][m][met]['value']:>14.4f}" for m in models))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=VAL_USERS)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    print_table(main(n_users=args.users, out_path=args.out))
