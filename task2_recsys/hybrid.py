"""Item-to-item neighbours and score blending (hybrids).

ItemKNN: s(u, j) = sum over items i the user liked in train of cosine(i, j), where the cosine is
over the users who liked each item. Cold items have no likes, so they all score 0.

Blend: weighted sum of per-user z-scored score vectors. The z-score is taken over whatever
candidate set is being ranked (all items for the warm protocol, the 100 candidates for cold),
so scores from different models (dot products, cosines, counts) become comparable.
"""

import numpy as np
import scipy.sparse as sp
import torch


class ItemKNN:
    device = torch.device("cpu")

    def __init__(self, train_csr):
        self.R = train_csr.tocsr()
        c = np.asarray(self.R.sum(axis=0)).ravel()
        w = np.where(c > 0, 1.0 / np.sqrt(np.maximum(c, 1)), 0.0)
        self.Rn = (self.R @ sp.diags(w)).tocsr()          # columns scaled by 1 / sqrt(item count)
        self.RnT = self.Rn.T.tocsr()

    def score_all(self, users):
        Ru = self.R[users.cpu().numpy()]
        return torch.as_tensor(((Ru @ self.RnT) @ self.Rn).toarray(), dtype=torch.float32)

    def score_items(self, users, items):
        return torch.gather(self.score_all(users), 1, items.cpu())


def _z(scores):
    scores = scores.detach().cpu().float()
    return (scores - scores.mean(-1, keepdim=True)) / (scores.std(-1, keepdim=True) + 1e-8)


class Blend:
    """score = sum_k weight_k * z(model_k scores)."""
    device = torch.device("cpu")

    def __init__(self, parts):
        self.parts = parts          # [(model, weight), ...]

    def score_all(self, users):
        return sum(w * _z(m.score_all(users)) for m, w in self.parts)

    def score_items(self, users, items):
        return sum(w * _z(m.score_items(users, items)) for m, w in self.parts)


class UserAlphaBlend:
    """z(base) + alpha_u * z(content), with a per-user alpha.

    alpha_u = alpha * (likes_u / median_likes) ** gamma, clipped to [alpha/4, 4*alpha].
    gamma = 0 gives one alpha for everyone (the plain Blend); gamma > 0 leans on content more for
    users with a long history and on the base (popularity) more for users with little history.
    """
    device = torch.device("cpu")

    def __init__(self, base, content, alpha, counts, gamma=0.0):
        self.base, self.content = base, content
        ratio = np.maximum(counts, 1) / max(np.median(counts), 1)
        self.alpha_u = np.clip(alpha * ratio ** gamma, alpha / 4, alpha * 4)

    def _alpha(self, users):
        return torch.as_tensor(self.alpha_u[users.cpu().numpy()], dtype=torch.float32).unsqueeze(-1)

    def score_all(self, users):
        return _z(self.base.score_all(users)) + self._alpha(users) * _z(self.content.score_all(users))

    def score_items(self, users, items):
        return _z(self.base.score_items(users, items)) + self._alpha(users) * _z(self.content.score_items(users, items))


class TwoStage:
    """Retrieve by content, then re-rank the shortlist by popularity (no weighted sum anywhere).

    Stage 1 (retrieval): keep the `n_retrieve` candidates with the highest content similarity to the
    user, out of whatever candidate set is being ranked (all items for the warm protocol, the 100
    candidates for cold). Nothing outside that shortlist can be recommended, so a globally popular
    but irrelevant recipe cannot appear.
    Stage 2 (re-ranking): order the shortlist by **(log popularity, content similarity)
    lexicographically** - popularity decides, and content similarity breaks every popularity tie.

    Why lexicographic and not z(log pop) + epsilon * z(content): in the cold protocol all 100
    candidates are cold items with zero train likes, so log popularity is CONSTANT across them. A
    re-rank that only looks at popularity would leave the cold shortlist in arbitrary order and
    collapse the cold result to chance. Lexicographic ordering makes content the ordering signal
    exactly where popularity cannot discriminate, with no epsilon to tune: a cold shortlist is
    ordered purely by content, so TwoStage's cold ranking is identical to the content model's for
    every rank <= n_retrieve.

    Implementation of the lexicographic key as a single score (so the shared evaluator works
    unchanged): score = dense_rank(log popularity) + 0.999 * (content - min) / (max - min). The
    dense rank over the log-popularity values is an integer, and the content term is confined to
    [0, 0.999), so any difference in popularity dominates any difference in content, while exact
    ties in both stay exact ties (the evaluator breaks those at random, as for every other model).
    Candidates outside the shortlist are mapped into [-1, -0.5], below every shortlist score and
    still ordered by content, so they are only ever reached after all `n_retrieve` shortlist slots.

    Two things to keep in mind when reading its numbers:
    - The shortlist is chosen before the evaluator masks the user's train positives and the cold
      items, exactly as `Blend`'s z-scores are computed over the unmasked candidate set. For a heavy
      user some shortlist slots are therefore spent on recipes they already liked.
    - If a user's content scores are all equal (no train likes at all, so the content model returns
      zeros) retrieval cannot discriminate; that row falls back to ranking everything by popularity
      rather than picking an arbitrary shortlist.
    """
    device = torch.device("cpu")

    def __init__(self, pop, content, n_retrieve):
        self.pop, self.content, self.n = pop, content, int(n_retrieve)
        logpop = pop.score_all(torch.arange(1)).detach().cpu().numpy()[0].astype(float)
        self.pop_rank = np.unique(logpop, return_inverse=True)[1].astype(np.float64)

    def _combine(self, c, pr):
        """c, pr: (n_users, n_candidates) content scores and log-popularity dense ranks."""
        c = np.asarray(c, dtype=np.float64)
        lo, hi = c.min(1, keepdims=True), c.max(1, keepdims=True)
        span = hi - lo
        flat = span <= 0                                     # no content signal for this user
        cn = 0.999 * np.where(flat, 0.0, (c - lo) / np.where(flat, 1.0, span))
        n = min(self.n, c.shape[1])
        if n >= c.shape[1]:
            shortlist = np.ones(c.shape, dtype=bool)
        else:
            shortlist = np.zeros(c.shape, dtype=bool)
            np.put_along_axis(shortlist, np.argpartition(-c, n - 1, axis=1)[:, :n], True, axis=1)
            shortlist |= flat                                # degenerate row: rank everything
        return torch.as_tensor(np.where(shortlist, pr + cn, -1.0 + 0.5 * cn), dtype=torch.float32)

    def score_all(self, users):
        c = self.content.score_all(users).detach().cpu().numpy()
        return self._combine(c, np.broadcast_to(self.pop_rank[None, :], c.shape))

    def score_items(self, users, items):
        c = self.content.score_items(users, items).detach().cpu().numpy()
        return self._combine(c, self.pop_rank[items.detach().cpu().numpy()])
