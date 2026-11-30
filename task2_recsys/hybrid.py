"""Item-to-item KNN and score blending (hybrids).

Blend z-scores each model's scores over the candidate set being ranked, so dot products, cosines and
counts become comparable, then takes a weighted sum.
"""

import numpy as np
import scipy.sparse as sp
import torch


class ItemKNN:
    """s(u, j) = sum over train-liked items i of cosine(i, j) over item likers. Cold items score 0."""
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
    """z(base) + alpha_u * z(content); alpha_u = alpha * (likes_u / median) ** gamma, clipped to [alpha/4, 4*alpha]."""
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
