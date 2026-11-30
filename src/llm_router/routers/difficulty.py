"""Topic routing with a difficulty measure: the fallback for unfamiliar questions.

Difficulty d(x) = predicted share of the pool's models that answer x satisfactorily (0 = nobody, 1 = everybody),
from a ridge regression on the question's embedding and simple text features (length, digits, code, ...). It is a
smooth function of the whole embedding, not of the nearest cluster, so it still says something about a kind of
question the clusters have never seen.

Per model a, the topic table's estimate is shifted by how that model's success moves with difficulty:
    q_a(x) = topic_a(x) + b_a * (d(x) - mean d)
with b_a fitted by least squares on the training residuals (score_a - topic_a). Harder questions (low d) lower
the small models' estimates more than the big model's, so the mode's trade-off moves towards stronger models.
"""
from __future__ import annotations

import numpy as np


class TopicDifficulty:
    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def _X(self, data):
        return np.hstack([data.emb, data.hand, np.log1p(np.asarray(data.prompt_tokens, float))[:, None]])

    def fit(self, data, topic_router, tau: float | np.ndarray = 1.0):
        X = self._X(data)
        Y = np.where(np.isfinite(data.Q), data.Q, np.nan)
        tau = np.broadcast_to(np.asarray(tau, float), (len(data),))
        solved = np.nanmean(np.where(np.isfinite(Y), (Y >= tau[:, None] - 1e-9).astype(float), np.nan), axis=1)
        ok = np.isfinite(solved)
        self.mu_, self.sd_ = X[ok].mean(0), X[ok].std(0) + 1e-6
        Z = (X[ok] - self.mu_) / self.sd_
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.w_ = np.linalg.solve(A, Z.T @ (solved[ok] - solved[ok].mean()))
        self.b0_ = float(solved[ok].mean())
        d = self.difficulty(data)
        self.dmean_ = float(np.nanmean(d))
        tq = topic_router.predict(data).q
        R = Y - tq
        self.b_ = np.zeros(Y.shape[1])
        for a in range(Y.shape[1]):
            m = np.isfinite(R[:, a])
            dc = d[m] - self.dmean_
            self.b_[a] = float((dc @ R[m, a]) / max(1e-9, dc @ dc))
        return self

    def difficulty(self, data) -> np.ndarray:
        return np.clip(self.b0_ + ((self._X(data) - self.mu_) / self.sd_) @ self.w_, 0.0, 1.0)

    def adjust(self, data, topic_q: np.ndarray) -> np.ndarray:
        return topic_q + (self.difficulty(data) - self.dmean_)[:, None] * self.b_[None, :]
