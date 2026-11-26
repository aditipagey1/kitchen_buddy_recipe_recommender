"""Task 2 models.

Every model exposes the same two scoring calls, so one evaluator judges them all:
    score_all(users)         -> (len(users), n_items) scores over every item
    score_items(users, items)-> (len(users), m) scores for given items per user
"""

import numpy as np
import torch
import torch.nn as nn


class Popularity:
    """Score = number of train positives (or its log). Cold items have count 0, so they tie."""
    device = torch.device("cpu")

    def __init__(self, item_pop: np.ndarray, log: bool = False):
        self.pop = torch.as_tensor(item_pop, dtype=torch.float32)
        if log:                                  # log(1 + count): tames the heavy tail of like counts
            self.pop = torch.log1p(self.pop)

    def score_all(self, users):
        return self.pop[None, :].expand(len(users), -1)

    def score_items(self, users, items):
        return self.pop[items]


class BPR(nn.Module):
    """Baseline: score(u, i) = b_i + gamma_u . e_i (no user bias: it cannot change a user's ranking)."""

    def __init__(self, n_users: int, n_items: int, k: int = 32, init_std: float = 0.1):
        super().__init__()
        self.user = nn.Embedding(n_users, k)
        self.item = nn.Embedding(n_items, k)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.user.weight, std=init_std)
        nn.init.normal_(self.item.weight, std=init_std)
        nn.init.zeros_(self.item_bias.weight)   # cold items keep this untouched init

    @property
    def device(self):
        return self.user.weight.device

    def item_repr(self, items):
        """(item vector g_i, item bias b_i). BPRContent overrides this to add the content term."""
        return self.item(items), self.item_bias(items).squeeze(-1)

    def forward(self, users, items):
        g, b = self.item_repr(items)
        return b + (self.user(users) * g).sum(-1)

    def reg_terms(self, users, pos, neg):
        """Embeddings touched by the batch, for the L2 penalty."""
        return [self.user(users), self.item(pos), self.item(neg),
                self.item_bias(pos), self.item_bias(neg)]

    @torch.no_grad()
    def score_all(self, users):
        g, b = self.item_repr(torch.arange(self.item.num_embeddings, device=self.device))
        return self.user(users.to(self.device)) @ g.T + b

    @torch.no_grad()
    def score_items(self, users, items):
        users, items = users.to(self.device), items.to(self.device)
        g, b = self.item_repr(items)                      # (n, m, k), (n, m)
        return b + (self.user(users)[:, None, :] * g).sum(-1)


class BPRContent(BPR):
    """Actual model: score(u, i) = (b_i + w.x_i) + gamma_u . (e_i + W x_i).

    x_i = [mean of the item's ingredient vectors, mean of its tag vectors].
    With W = 0 and w = 0 this is exactly BPR (the nested property).

    Cold items: their free parts (e_i, b_i) were never trained, so they are zeroed
    when scoring and only the content term speaks. `use_ing` / `use_tags` switch
    off one feature family for the ablations.
    """

    def __init__(self, n_users, n_items, k, ing_idx, tag_idx, n_ing, n_tag, cold_idx,
                 use_ing=True, use_tags=True, init_std=0.1, content_init_std=0.01, pool="mean"):
        super().__init__(n_users, n_items, k, init_std)
        assert pool in ("mean", "sqrt"), pool          # sqrt = sum / sqrt(n)
        self.n_ing, self.n_tag, self.use_ing, self.use_tags, self.pool = n_ing, n_tag, use_ing, use_tags, pool
        self.ing_emb = nn.Embedding(n_ing + 1, k, padding_idx=n_ing)
        self.tag_emb = nn.Embedding(n_tag + 1, k, padding_idx=n_tag)
        nn.init.normal_(self.ing_emb.weight, std=init_std)
        nn.init.normal_(self.tag_emb.weight, std=init_std)
        with torch.no_grad():
            self.ing_emb.weight[n_ing].zero_()
            self.tag_emb.weight[n_tag].zero_()
        self.proj = nn.Linear(2 * k, k, bias=False)            # W
        self.content_bias = nn.Linear(2 * k, 1, bias=False)    # w
        nn.init.normal_(self.proj.weight, std=content_init_std)
        nn.init.zeros_(self.content_bias.weight)               # starts exactly at the baseline's bias
        self.register_buffer("ing_idx", torch.as_tensor(ing_idx, dtype=torch.long))
        self.register_buffer("tag_idx", torch.as_tensor(tag_idx, dtype=torch.long))
        is_cold = torch.zeros(n_items, dtype=torch.bool)
        is_cold[torch.as_tensor(np.asarray(cold_idx), dtype=torch.long)] = True
        self.register_buffer("is_cold", is_cold)

    def _pool(self, emb, idx, pad):
        """Pool the non-pad vectors: mean, or sum / sqrt(n). An empty list gives the zero vector."""
        keep = (idx != pad).unsqueeze(-1).to(emb.weight.dtype)
        total, n = (emb(idx) * keep).sum(-2), keep.sum(-2).clamp(min=1.0)
        return total / n if self.pool == "mean" else total / n.sqrt()

    def pooled(self, items):
        """x_i: (..., 2k) ingredient-mean and tag-mean, concatenated."""
        ing = self._pool(self.ing_emb, self.ing_idx[items], self.n_ing)
        tag = self._pool(self.tag_emb, self.tag_idx[items], self.n_tag)
        if not self.use_ing:
            ing = torch.zeros_like(ing)
        if not self.use_tags:
            tag = torch.zeros_like(tag)
        return torch.cat([ing, tag], dim=-1)

    def item_repr(self, items):
        x = self.pooled(items)
        free = (~self.is_cold[items]).unsqueeze(-1).to(x.dtype)   # 0 for cold items
        g = self.item(items) * free + self.proj(x)                # e_i + W x_i
        b = self.item_bias(items).squeeze(-1) * free.squeeze(-1) + self.content_bias(x).squeeze(-1)
        return g, b

    def content_reg(self, pos, neg):
        """Extra L2 on the content path: W, w and the pooled vectors used in the batch."""
        x = torch.cat([self.pooled(pos), self.pooled(neg)])
        return (self.proj.weight ** 2).sum() + (self.content_bias.weight ** 2).sum() \
            + (x ** 2).sum() / len(pos)


class ContentOnly:
    """No learning. A user's profile is the mean TF-IDF content vector of the recipes they liked
    in train; recipes are scored by cosine similarity with that profile."""
    device = torch.device("cpu")

    def __init__(self, train_csr, ing_idx, tag_idx, n_ing, n_tag):
        import scipy.sparse as sp
        n_items = ing_idx.shape[0]
        rows, cols = [], []
        for idx, pad, offset in ((ing_idx, n_ing, 0), (tag_idx, n_tag, n_ing)):
            r, c = np.nonzero(idx != pad)
            rows.append(r)
            cols.append(idx[r, c] + offset)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        X = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_items, n_ing + n_tag))
        idf = np.log(n_items / (1.0 + np.asarray(X.sum(axis=0)).ravel()))
        X = X @ sp.diags(np.maximum(idf, 0.0))
        norm = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        self.X = sp.diags(1.0 / np.maximum(norm, 1e-12)) @ X          # unit-length item vectors
        self.train_csr = train_csr

    def score_all(self, users):
        U = self.train_csr[users.cpu().numpy()] @ self.X               # sum of liked items' vectors
        norm = np.sqrt(np.asarray(U.multiply(U).sum(axis=1)).ravel())
        import scipy.sparse as sp
        U = sp.diags(1.0 / np.maximum(norm, 1e-12)) @ U
        return torch.as_tensor((U @ self.X.T).toarray(), dtype=torch.float32)

    def score_items(self, users, items):
        return torch.gather(self.score_all(users), 1, items.cpu())


class ContentProfile:
    """ContentOnly with a configurable user profile, for the app's fold-in.

    Item vectors: TF-IDF over core ingredients and tags (unit length), optionally concatenated with
    `nut_weight` times the unit-length standardized nutrition vector (7 nutrients + log minutes), and
    optionally `emb_weight` times the unit-length mean of the recipe's Word2Vec ingredient vectors, which
    lets near-matching ingredients count (cheddar against monterey jack) instead of only exact overlap.
    User profile: weighted mean of the items they liked in train, weight decay ** recency_rank
    (0 = most recent), using only their `cap` most recent likes. Score = cosine similarity.

    decay=1.0, cap=None, nut_weight=0 reproduces ContentOnly.
    """
    device = torch.device("cpu")

    def __init__(self, data, feats, decay=1.0, cap=None, nut_weight=0.0, emb_weight=0.0):
        import scipy.sparse as sp
        base = ContentOnly(data.train_csr, feats.ing_idx, feats.tag_idx, feats.n_ing, feats.n_tag)
        X = base.X
        if emb_weight > 0:                       # soft ingredient matching via Word2Vec
            from task2_recsys.w2v import load_vectors
            E = load_vectors(feats.n_ing)
            if E is not None:
                B = (feats.ing_idx != feats.n_ing)
                rows, cols = np.nonzero(B)
                counts = np.maximum(B.sum(1, keepdims=True), 1)
                pooled = np.zeros((feats.ing_idx.shape[0], E.shape[1]))
                np.add.at(pooled, rows, E[feats.ing_idx[rows, cols]])
                pooled = pooled / counts
                pooled = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
                X = sp.hstack([X, sp.csr_matrix(emb_weight * pooled)]).tocsr()
        if nut_weight > 0:
            nut = np.asarray(feats.nutrition, dtype=float)
            nut = nut / np.maximum(np.linalg.norm(nut, axis=1, keepdims=True), 1e-12)
            X = sp.hstack([X, sp.csr_matrix(nut_weight * nut)]).tocsr()
            X = sp.diags(1.0 / np.maximum(np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel()), 1e-12)) @ X
        self.X = X.tocsr()
        keep = np.ones(len(data.train_u), dtype=bool) if cap is None else data.train_recency < cap
        w = decay ** data.train_recency[keep]
        self.W = sp.csr_matrix((w, (data.train_u[keep], data.train_i[keep])),
                              shape=(data.n_users, data.n_items))

    def score_all(self, users):
        import scipy.sparse as sp
        U = self.W[users.cpu().numpy()] @ self.X
        norm = np.sqrt(np.asarray(U.multiply(U).sum(axis=1)).ravel())
        U = sp.diags(1.0 / np.maximum(norm, 1e-12)) @ U
        return torch.as_tensor((U @ self.X.T).toarray(), dtype=torch.float32)

    def score_items(self, users, items):
        return torch.gather(self.score_all(users), 1, items.cpu())


class MaxSimContent:
    """Score a candidate by how close it is to the user's CLOSEST liked recipes, not to their average.

    score(u, j) = mean of the top-`m` cosine similarities between j and the recipes u liked in train
    (m=1 is the single nearest liked recipe). Averaging a profile blurs a user with several unrelated
    tastes - eggplant parmesan plus cookies averages to neither - while this keeps each taste intact.
    Only the user's `max_liked` most recent likes are used, to bound the cost for very heavy users.
    """
    device = torch.device("cpu")

    def __init__(self, data, feats, m=1, nut_weight=0.0, max_liked=200):
        self.X = ContentProfile(data, feats, nut_weight=nut_weight).X
        self.m, self.max_liked = m, max_liked
        keep = data.train_recency < max_liked
        order = np.lexsort((data.train_recency[keep], data.train_u[keep]))
        self.liked = {}
        u_sorted, i_sorted = data.train_u[keep][order], data.train_i[keep][order]
        bounds = np.searchsorted(u_sorted, np.arange(data.n_users + 1))
        for u in range(data.n_users):
            self.liked[u] = i_sorted[bounds[u]:bounds[u + 1]]

    def _scores(self, u, cand=None):
        liked = self.liked.get(u, np.empty(0, dtype=int))
        n_out = self.X.shape[0] if cand is None else len(cand)
        if len(liked) == 0:
            return np.zeros(n_out)
        target = self.X if cand is None else self.X[cand]
        sim = np.asarray((target @ self.X[liked].T).todense())        # (candidates, liked)
        m = min(self.m, sim.shape[1])
        return np.sort(sim, axis=1)[:, -m:].mean(axis=1)

    def score_all(self, users):
        return torch.as_tensor(np.stack([self._scores(int(u)) for u in users.cpu().numpy()]), dtype=torch.float32)

    def score_items(self, users, items):
        items = items.cpu().numpy()
        return torch.as_tensor(np.stack([self._scores(int(u), items[r]) for r, u in enumerate(users.cpu().numpy())]),
                               dtype=torch.float32)
