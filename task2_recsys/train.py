"""BPR training with uniform or popularity^0.75 negatives and early stopping."""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from task2_recsys.config import TrainConfig, set_seed
from task2_recsys.evaluate import quick_ndcg10


class NegativeSampler:
    """Draw items the user has not liked in train, from the warm items only
    (so cold items never receive a gradient and keep their initial embedding)."""

    def __init__(self, data, mode: str, seed: int):
        self.n_items = data.n_items
        self.warm = np.flatnonzero(data.warm_mask)
        self.keys = np.sort(data.train_u.astype(np.int64) * data.n_items + data.train_i)
        self.rng = np.random.default_rng(seed)
        if mode == "pop":
            w = data.item_pop[self.warm].astype(float) ** 0.75
            self.cdf = np.cumsum(w / w.sum())
        else:
            assert mode == "uniform", mode
            self.cdf = None

    def _draw(self, n):
        if self.cdf is None:
            return self.warm[self.rng.integers(0, len(self.warm), n)]
        return self.warm[np.minimum(np.searchsorted(self.cdf, self.rng.random(n)), len(self.warm) - 1)]

    def _is_positive(self, users, items):
        key = users.astype(np.int64) * self.n_items + items
        pos = np.searchsorted(self.keys, key)
        return (pos < len(self.keys)) & (self.keys[np.minimum(pos, len(self.keys) - 1)] == key)

    def sample(self, users):
        neg = self._draw(len(users))
        for _ in range(20):                      # rejection: resample liked items
            bad = self._is_positive(users, neg)
            if not bad.any():
                break
            neg[bad] = self._draw(int(bad.sum()))
        return neg


def train_bpr(model, data, cfg: TrainConfig, verbose=True):
    """Train in place, restore the best weights by validation NDCG@10, return the history."""
    set_seed(cfg.seed)
    dev = model.device
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sampler = NegativeSampler(data, cfg.neg, cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    val_users = None
    if cfg.val_users is not None and cfg.val_users < data.n_users:
        val_users = np.sort(rng.choice(data.n_users, cfg.val_users, replace=False))

    best, best_state, bad_epochs, history = -1.0, None, 0, []
    n = len(data.train_u)
    sample_w = np.where(data.train_rating >= 5, cfg.rating_weight, 1.0)
    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            u, i = data.train_u[idx], data.train_i[idx]
            j = sampler.sample(u)
            ut, it, jt = (torch.as_tensor(a, device=dev) for a in (u, i, j))
            diff = model(ut, it) - model(ut, jt)
            l2 = sum((t ** 2).sum() for t in model.reg_terms(ut, it, jt)) / len(idx)
            w = torch.as_tensor(sample_w[idx], dtype=torch.float32, device=dev)
            loss = (w * -F.logsigmoid(diff)).sum() / w.sum() + cfg.reg * l2
            if hasattr(model, "content_reg"):
                loss = loss + cfg.reg_content * model.content_reg(it, jt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        score = quick_ndcg10(model, data, val_users)
        history.append({"epoch": epoch, "loss": total / n, "val_ndcg@10": score})
        if verbose:
            print(f"epoch {epoch:>2}  loss {total / n:.4f}  val ndcg@10 {score:.4f}  ({time.time() - t0:.1f}s)")
        if score > best:
            best, best_state, bad_epochs = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return history
