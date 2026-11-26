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
