"""Success-profile space: bring questions together when the same models succeed and fail on them.

A question's success profile is its vector of model scores minus their mean (only differences between models
change a routing decision). Two ways to build a space where nearby questions share a profile, both learned on
training questions only, so a new question never needs labels:

  ridge   predicted profile: ridge map question embedding -> profile (cross-fitted for training rows), scaled
          to unit median norm and appended to the embedding with weight beta. Questions whose predicted winners
          and losers match move closer.
  metric  learned metric: a projection W (d -> 64) trained so that cos(Wx_i, Wx_j) tracks the similarity of the
          profiles of i and j, on pairs drawn mostly from each question's semantic neighbours (the pairs a
          neighbour router actually compares). The space is [x, beta * unit(Wx)].

Routing in the space reuses the strongest existing structure: fine-topic estimate + shrunk neighbour residuals
(ResidualKNNRouter, level='source'). Only the neighbourhoods change; the topic classifier keeps using the plain
question embedding (emb_q).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .base import QualityRouter, RouterData, nan_col_mean
from .residual import ResidualKNNRouter
from .tokens import TokenModel


def _unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def profiles(Y: np.ndarray) -> np.ndarray:
    Yf = np.where(np.isfinite(Y), Y, nan_col_mean(Y))
    return Yf - Yf.mean(1, keepdims=True)


class RidgeProfileMap:
    def __init__(self, alpha: float = 3.0, folds: int = 5):
        self.alpha, self.folds = alpha, folds

    @staticmethod
    def _solve(X, R, alpha):
        mx, mr = X.mean(0), R.mean(0)
        W = np.linalg.solve((X - mx).T @ (X - mx) + alpha * np.eye(X.shape[1]), (X - mx).T @ (R - mr))
        return W, mx, mr

    def fit(self, X, R):
        self.W_, self.mx_, self.mr_ = self._solve(X, R, self.alpha)
        oof = np.empty_like(R)
        f = np.random.default_rng(0).permutation(len(X)) % self.folds
        for k in range(self.folds):
            tr, te = f != k, f == k
            W, mx, mr = self._solve(X[tr], R[tr], self.alpha)
            oof[te] = (X[te] - mx) @ W + mr
        self.scale_ = float(np.median(np.linalg.norm(oof, axis=1))) + 1e-6
        self.oof_ = oof / self.scale_
        return self

    def transform(self, X):
        return ((X - self.mx_) @ self.W_ + self.mr_) / self.scale_


class MetricProfileMap:
    """Linear metric learning with Adam on sampled pairs (numpy only)."""

    def __init__(self, dim: int = 64, epochs: int = 30, pairs_per_epoch: int = 60000, lr: float = 3e-3,
                 l2: float = 1e-4, n_nb: int = 30, bandwidth: float = 0.35, seed: int = 0):
        self.dim, self.epochs, self.ppe, self.lr, self.l2 = dim, epochs, pairs_per_epoch, lr, l2
        self.n_nb, self.bw, self.seed = n_nb, bandwidth, seed

    def _pairs(self, X, rng, nb):
        n = len(X)
        i = rng.integers(0, n, self.ppe)
        near = rng.random(self.ppe) < 0.75
        j = np.where(near, nb[i, rng.integers(0, nb.shape[1], self.ppe)], rng.integers(0, n, self.ppe))
        return i, j

    def fit(self, X, R):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        S = X @ X.T
        np.fill_diagonal(S, -np.inf)
        nb = np.argpartition(-S, self.n_nb, axis=1)[:, : self.n_nb]
        W = rng.normal(0, 1 / np.sqrt(d), (d, self.dim))
        m, v = np.zeros_like(W), np.zeros_like(W)
        step = 0
        for ep in range(self.epochs):
            i, j = self._pairs(X, rng, nb)
            # target in [-1, 1]: 1 when the profiles match, falling with their mean squared difference
            t = 2 * np.exp(-((R[i] - R[j]) ** 2).mean(1) / (2 * self.bw ** 2)) - 1
            for s in range(0, len(i), 4096):
                a, b, tt = X[i[s:s + 4096]], X[j[s:s + 4096]], t[s:s + 4096]
                za, zb = a @ W, b @ W
                na, nbn = np.linalg.norm(za, axis=1, keepdims=True) + 1e-8, np.linalg.norm(zb, axis=1, keepdims=True) + 1e-8
                ua, ub = za / na, zb / nbn
                c = (ua * ub).sum(1, keepdims=True)
                g = 2 * (c - tt[:, None]) / len(tt)                   # dL/dc
                gza = g * (ub - c * ua) / na                          # d cos / d za
                gzb = g * (ua - c * ub) / nbn
                gW = a.T @ gza + b.T @ gzb + self.l2 * W
                step += 1
                m = 0.9 * m + 0.1 * gW
                v = 0.999 * v + 0.001 * gW ** 2
                W -= self.lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        self.W_ = W
        self.oof_ = _unit(X @ W)        # metric learning has no target leakage per row: a row's own profile is
        return self                     # only used through pairs with other rows

    def transform(self, X):
        return _unit(X @ self.W_)


class ProfileSpaceRouter(QualityRouter):
    def __init__(self, method: str = "ridge", beta: float = 1.0, k: int = 32, shrink: float = 8.0,
                 temperature: float = 0.05, level: str = "source"):
        super().__init__(TokenModel("knn"))
        self.method, self.beta, self.k, self.shrink, self.temperature, self.level = method, beta, k, shrink, temperature, level
        self.name = f"profile[{method},b={beta},k={k},s={shrink},{level}]"

    def _space(self, X, Z):
        return _unit(np.hstack([X, self.beta * Z])) if self.beta > 0 else X

    def _fit_target(self, data: RouterData, Y: np.ndarray):
        X = data.emb_q if data.emb_q is not None else data.emb
        R = profiles(Y)
        self.map_ = (RidgeProfileMap() if self.method == "ridge" else MetricProfileMap()).fit(X, R)
        self.inner_ = ResidualKNNRouter(k=self.k, temperature=self.temperature, shrink=self.shrink, level=self.level)
        self.inner_.fit(replace(data, emb=self._space(X, self.map_.oof_), emb_q=X, Q=Y))

    def _view(self, data):
        X = data.emb_q if data.emb_q is not None else data.emb
        return replace(data, emb=self._space(X, self.map_.transform(X)), emb_q=X)

    def _predict_target(self, data: RouterData):
        # inner.predict includes its out-of-distribution fallback to the topic estimate, as fine_resid_knn does
        return self.inner_.predict(self._view(data)).q, None

    def space(self, data: RouterData) -> np.ndarray:
        return self._view(data).emb


def profile_specs():
    from ..eval.experiment import RouterSpec

    grid = lambda m, b: [(lambda m=m, b=b, k=k, s=s: ProfileSpaceRouter(method=m, beta=b, k=k, shrink=s))
                         for k in (32, 96) for s in (8.0, 32.0)]
    return [RouterSpec(f"profile_{m}_b{b:g}", False, grid(m, b), note="success-profile space + fine-topic residual kNN")
            for m in ("ridge", "metric") for b in (0.5, 1.0, 2.0)]
