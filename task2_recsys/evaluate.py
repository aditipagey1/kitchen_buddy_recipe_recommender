"""One evaluator for every Task 2 model, so all numbers use the same protocol.

Warm protocol: for each user, score every item, mask cold items and the user's
train positives (at test also the validation item), and rank the held-out item
(ties broken randomly). Pairwise accuracy compares the held-out item with
N_PAIR_NEG random unseen warm items.

Cold protocol: rank the true cold item against its 99 fixed negatives.
"""

import numpy as np
import torch

from shared.metrics import (bootstrap_ci, hit_rate_at_k, ndcg_at_k, pairwise_accuracy,
                            per_query_ndcg, ranks_of_targets)
from task2_recsys.config import HR_KS, N_PAIR_NEG, SEED


def _warm_mask_batch(data, users, split):
    """(len(users), n_items) bool: True = ignore this candidate."""
    mask = data.train_csr[users].toarray() > 0
    mask[:, ~data.warm_mask] = True
    if split == "test":
        mask[np.arange(len(users)), data.val_item[users]] = True
    return mask


@torch.no_grad()
def evaluate_warm(model, data, split="val", users=None, batch_size=512, seed=SEED):
    """Per-user ranks and pairwise accuracy. `users=None` means every user."""
    assert split in ("val", "test")
    target = data.val_item if split == "val" else data.test_item
    users = np.arange(data.n_users) if users is None else np.asarray(users)
    rng = np.random.default_rng(seed)
    ranks, pair = [], []
    for start in range(0, len(users), batch_size):
        u = users[start:start + batch_size]
        scores = model.score_all(torch.as_tensor(u, device=model.device)).float().cpu().numpy()
        mask = _warm_mask_batch(data, u, split)
        t = target[u]
        ranks.append(ranks_of_targets(scores, t, exclude_mask=mask, rng=rng))
        for r, ti in enumerate(t):
            allowed = np.flatnonzero(~mask[r])
            allowed = allowed[allowed != ti]
            neg = rng.choice(allowed, N_PAIR_NEG, replace=False)
            pair.append(pairwise_accuracy(scores[r, ti:ti + 1], scores[r, neg][None, :]))
    return {"users": users, "ranks": np.concatenate(ranks), "pairwise": np.array(pair)}


@torch.no_grad()
def evaluate_cold(model, data, batch_size=512, seed=SEED, idx=None):
    """Sampled cold-start protocol: the positive (column 0) against 99 negatives.
    `idx` optionally restricts to a subset of the cold queries (used for the tuning / report halves)."""
    rng = np.random.default_rng(seed)
    q_users, q_pos, q_negs = data.cold_users, data.cold_pos, data.cold_negs
    if idx is not None:
        q_users, q_pos, q_negs = q_users[idx], q_pos[idx], q_negs[idx]
    ranks, pair = [], []
    for start in range(0, len(q_pos), batch_size):
        sl = slice(start, start + batch_size)
        items = np.concatenate([q_pos[sl, None], q_negs[sl]], axis=1)
        users = torch.as_tensor(q_users[sl], device=model.device)
        scores = model.score_items(users, torch.as_tensor(items, device=model.device)).float().cpu().numpy()
        ranks.append(ranks_of_targets(scores, np.zeros(len(items), dtype=int), rng=rng))
        pair.append(np.array([pairwise_accuracy(s[:1], s[1:][None, :]) for s in scores]))
    return {"users": q_users, "ranks": np.concatenate(ranks), "pairwise": np.concatenate(pair)}


def summarize(res, ks=HR_KS, with_ci=True) -> dict:
    """Metric name -> (value, (lo, hi) or None), named as in the results contract."""
    ranks, pair = res["ranks"], res["pairwise"]
    per_user = {"ndcg@10": per_query_ndcg(ranks, 10), "pairwise_acc": pair,
                **{f"hr@{k}": (ranks <= k).astype(float) for k in ks}}
    return {m: (float(v.mean()), bootstrap_ci(v) if with_ci else None) for m, v in per_user.items()}


def summarize_buckets(res, data) -> dict:
    """Same metrics, per user-activity bucket (warm protocol only)."""
    buckets = data.user_bucket[res["users"]]
    return {b: summarize({"ranks": res["ranks"][buckets == b], "pairwise": res["pairwise"][buckets == b]})
            for b in ("light", "medium", "heavy")}


def quick_ndcg10(model, data, users) -> float:
    """Cheap validation score used for early stopping."""
    res = evaluate_warm(model, data, "val", users=users)
    return ndcg_at_k(res["ranks"], 10)
