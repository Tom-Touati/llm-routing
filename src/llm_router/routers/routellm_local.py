"""RouteLLM (Ong et al., ICLR 2025) re-implemented locally and trained on OUR labels (docs/gap_analysis.md, gap 6).

RouteLLM routes between a weak and a strong model with a score P(strong wins | query) and a threshold alpha.
The released checkpoints were trained for GPT-4 vs Mixtral, and two of them need OpenAI embeddings (a paid API),
so we rebuild the recipe on our weak/strong pair with our local embedder (bge-small):

  labels      strong wins = 1 if the strong model scores higher, 0 if the weak one does, ties = 0.5
  SW ranking  similarity-weighted Bradley-Terry: each training comparison is weighted gamma**(1 + S_i), with S_i the
              query's cosine similarity to training query i divided by the maximum over the training set (paper
              Sec. 4.1, gamma = 10). With two models the BT fit reduces to the weighted share of strong wins (+ prior).
  MF          s(M, q) = w2 . (v_M * (W1 e_q + b)); P(strong wins) = sigmoid(s(strong, q) - s(weak, q)); trained with
              binary cross-entropy (soft label 0.5 for ties); numpy + Adam.
Both expose `score(data)` (higher = send to strong) for RouteLLM-native evaluation, and act as two-arm
QualityRouters (q_strong = p, q_weak = 1 - p) so they also enter the latency-quality comparison.
"""
from __future__ import annotations

import numpy as np

from .base import QualityRouter, RouterData
from .tokens import TokenModel


def strong_wins(Q: np.ndarray, weak: int, strong: int) -> np.ndarray:
    qs, qw = np.nan_to_num(Q[:, strong]), np.nan_to_num(Q[:, weak])
    return np.where(qs > qw, 1.0, np.where(qw > qs, 0.0, 0.5))


class _PairRouter(QualityRouter):
    def __init__(self, weak: str, strong: str):
        super().__init__(TokenModel("knn"))
        self.weak, self.strong = weak, strong

    def _fit_target(self, data: RouterData, Y):
        self.w_, self.s_ = data.arm_ids.index(self.weak), data.arm_ids.index(self.strong)
        self._fit_pair(data, strong_wins(Y, self.w_, self.s_))

    def _predict_target(self, data: RouterData):
        p = np.clip(self.score(data), 0, 1)
        q = np.full((len(data), len(data.arm_ids)), 0.0)
        q[:, self.s_], q[:, self.w_] = p, 1 - p
        return q, None


class SWRankingRouter(_PairRouter):
    def __init__(self, weak="qwen3-0.6b", strong="qwen3-4b", gamma: float = 10.0, prior: float = 1.0):
        super().__init__(weak, strong)
        self.gamma, self.prior = gamma, prior
        self.name = f"routellm_sw[g={gamma}]"

    def _fit_pair(self, data, y):
        self.E_, self.y_ = data.emb, y
        self.base_ = float(y.mean())

    def score(self, data):
        S = data.emb @ self.E_.T
        S = S / np.maximum(S.max(1, keepdims=True), 1e-6)
        w = self.gamma ** (1 + S)
        return (w @ self.y_ + self.prior * self.base_) / (w.sum(1) + self.prior)


class MFRouteLLM(_PairRouter):
    def __init__(self, weak="qwen3-0.6b", strong="qwen3-4b", dim: int = 128, epochs: int = 200, lr: float = 3e-3,
                 l2: float = 1e-4, seed: int = 0):
        super().__init__(weak, strong)
        self.dim, self.epochs, self.lr, self.l2, self.seed = dim, epochs, lr, l2, seed
        self.name = f"routellm_mf[d={dim}]"

    def _fit_pair(self, data, y):
        rng = np.random.default_rng(self.seed)
        X = data.emb.astype(np.float64)
        n, d = X.shape
        P = {"W1": rng.normal(0, 1 / np.sqrt(d), (d, self.dim)), "b": np.zeros(self.dim),
             "vs": rng.normal(0, 0.1, self.dim), "vw": rng.normal(0, 0.1, self.dim), "w2": rng.normal(0, 0.1, self.dim)}
        m = {k: np.zeros_like(v) for k, v in P.items()}
        v2 = {k: np.zeros_like(v) for k, v in P.items()}
        for step in range(1, self.epochs + 1):
            h = X @ P["W1"] + P["b"]                       # (n, dim)
            dv = P["vs"] - P["vw"]
            z = (h * dv) @ P["w2"]                          # s(strong) - s(weak)
            p = 1 / (1 + np.exp(-z))
            g = (p - y) / n                                 # dBCE/dz
            gw2 = (h * dv).T @ g
            gdv = (h * P["w2"]).T @ g
            gh = np.outer(g, dv * P["w2"])
            grads = {"W1": X.T @ gh + self.l2 * P["W1"], "b": gh.sum(0), "vs": gdv, "vw": -gdv, "w2": gw2}
            for k in P:
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v2[k] = 0.999 * v2[k] + 0.001 * grads[k] ** 2
                P[k] -= self.lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8)
        self.P_ = P

    def score(self, data):
        P = self.P_
        z = ((data.emb @ P["W1"] + P["b"]) * (P["vs"] - P["vw"])) @ P["w2"]
        return 1 / (1 + np.exp(-z))
