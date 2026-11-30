"""Difficulty head (item-response theory): one difficulty number per question, one ability per model.

    P(model a answers x right) = sigmoid(slope_a * (ability_a - difficulty(x)))
    difficulty(x) = w . features(x) + c        features: the router's embedding, the hand features, log prompt tokens

A two-parameter logistic model as in educational testing, with the question's difficulty predicted from its text
instead of estimated per item, so it applies to new questions in about a millisecond. Unlike shifting every model's
estimate by the same amount, the logistic curve makes the gap between models depend on difficulty: on easy questions
every model is likely right (the cheapest suffices), in the middle the stronger models pull ahead, and on very hard
ones nobody is (paying for the big model buys little). Shown to people on a 0-10 scale. Used by economy mode.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class DifficultyHead:
    def __init__(self, l2: float = 1e-3, epochs: int = 400, lr: float = 0.05, seed: int = 0):
        self.l2, self.epochs, self.lr, self.seed = l2, epochs, lr, seed

    def _X(self, data, fit: bool = False) -> np.ndarray:
        X = np.hstack([data.emb, np.asarray(data.hand, float), np.log1p(np.asarray(data.prompt_tokens, float))[:, None]])
        if fit:
            self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-6
        return (X - self.mu_) / self.sd_

    def fit(self, data, tau: float | np.ndarray = 1.0) -> "DifficultyHead":
        """Success = score >= tau (per question: 1 for exact graders, a lower bar for partial-credit ones)."""
        X = self._X(data, fit=True)
        tau = np.broadcast_to(np.asarray(tau, float), (len(data),))[:, None]
        Q = np.asarray(data.Q, float)
        known = np.isfinite(Q)
        S = np.where(known, (np.nan_to_num(Q) >= tau - 1e-9).astype(float), 0.0)
        n, A = S.shape
        rng = np.random.default_rng(self.seed)
        w, c = rng.normal(0, 1e-3, X.shape[1]), 0.0
        logit = np.log(np.clip(S.sum(0) / np.maximum(known.sum(0), 1), 1e-3, 1 - 1e-3) /
                       (1 - np.clip(S.sum(0) / np.maximum(known.sum(0), 1), 1e-3, 1 - 1e-3)))
        ability, log_slope = logit.copy(), np.zeros(A)
        params = [w, np.array([c]), ability, log_slope]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        for t in range(1, self.epochs + 1):
            beta = X @ params[0] + params[1][0]
            slope = np.exp(params[3])
            z = slope[None, :] * (params[2][None, :] - beta[:, None])
            g = np.where(known, _sigmoid(z) - S, 0.0) / known.sum()        # d loss / d z
            gz_beta = -(g * slope[None, :]).sum(1)
            grads = [X.T @ gz_beta + 2 * self.l2 * params[0], np.array([gz_beta.sum()]),
                     (g * slope[None, :]).sum(0),
                     (g * slope[None, :] * (params[2][None, :] - beta[:, None])).sum(0)]
            for k, (p, gr) in enumerate(zip(params, grads)):          # Adam
                m[k] = 0.9 * m[k] + 0.1 * gr
                v[k] = 0.999 * v[k] + 0.001 * gr * gr
                p -= self.lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        self.w_, self.c_, self.ability_, self.slope_ = params[0], float(params[1][0]), params[2], np.exp(params[3])
        b = self.difficulty(data)
        self.lo_, self.hi_ = np.quantile(b, [0.01, 0.99])
        return self

    def difficulty(self, data) -> np.ndarray:
        return self._X(data) @ self.w_ + self.c_

    def score10(self, data) -> np.ndarray:
        """Difficulty on a 0-10 scale (0 = the easiest 1% of training questions, 10 = the hardest 1%)."""
        return np.clip(10 * (self.difficulty(data) - self.lo_) / max(self.hi_ - self.lo_, 1e-9), 0, 10)

    def proba(self, data) -> np.ndarray:
        """(n, models) probability that each model answers right."""
        b = self.difficulty(data)
        return _sigmoid(self.slope_[None, :] * (self.ability_[None, :] - b[:, None]))
