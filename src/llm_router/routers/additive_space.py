"""Additive success space: new = unit(x + s @ P), the semantic embedding plus a learned projection of each model's
success across several criteria (user proposal, 2026-11-29).

Success criteria per question and model (standardised): correctness relative to the other models, answer length
(log tokens relative to the other models: verbosity and so latency), and confidence (mean token log-probability,
for the arms that recorded it).

A new question's success is unknown, so the two sides of a comparison differ:
  keys    (training questions)  x + s_true @ P
  queries (new questions)       x + s_hat(x) @ P,  s_hat = ridge from the question embedding (cross-fitted in training)
P (criteria -> embedding size) is learned so that cos(query_i, key_j) tracks how alike the correctness profiles of
i and j are, on pairs drawn mostly from each question's semantic neighbours. symmetric=True puts predicted criteria
on both sides (ablation). Routing: fine-topic estimate + shrunk neighbour residuals, neighbours in this space.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .base import QualityRouter, RouterData
from .profile_space import RidgeProfileMap, _unit, profiles
from .residual import ResidualKNNRouter
from .tokens import TokenModel


def success_criteria(data: RouterData, Y: np.ndarray) -> np.ndarray:
    blocks = [profiles(Y)]
    if data.T is not None:
        lt = np.log1p(np.where(np.isfinite(data.T), data.T, np.nanmedian(data.T)))
        blocks.append(lt - lt.mean(1, keepdims=True))
    if data.conf is not None:
        c = data.conf[:, np.isfinite(data.conf).mean(0) > 0.5]
        if c.size:
            blocks.append(np.where(np.isfinite(c), c, np.nanmean(c, 0)))
    return np.hstack(blocks)


class AdditiveSuccessMap:
    def __init__(self, epochs: int = 30, pairs_per_epoch: int = 60000, lr: float = 3e-3, l2: float = 1e-3, n_nb: int = 30,
                 bandwidth: float = 0.35, symmetric: bool = False, combine: str = "add", seed: int = 0):
        self.combine = combine  # "add": x + sP (same space); "concat": [x, sP]
        self.epochs, self.ppe, self.lr, self.l2, self.n_nb = epochs, pairs_per_epoch, lr, l2, n_nb
        self.bw, self.symmetric, self.seed = bandwidth, symmetric, seed

    def fit(self, X, S, R):
        rng = np.random.default_rng(self.seed)
        self.smu_, self.ssd_ = S.mean(0), S.std(0) + 1e-6
        Sz = (S - self.smu_) / self.ssd_
        self.pred_ = RidgeProfileMap(alpha=3.0).fit(X, Sz)
        Shat = self.pred_.oof_ * self.pred_.scale_
        Skey = Shat if self.symmetric else Sz
        n, d = X.shape
        k = Sz.shape[1]
        Sim = X @ X.T
        np.fill_diagonal(Sim, -np.inf)
        nb = np.argpartition(-Sim, self.n_nb, axis=1)[:, : self.n_nb]
        P = rng.normal(0, 0.01, (k, d))
        m, v, step = np.zeros_like(P), np.zeros_like(P), 0
        for _ in range(self.epochs):
            i = rng.integers(0, n, self.ppe)
            near = rng.random(self.ppe) < 0.75
            j = np.where(near, nb[i, rng.integers(0, self.n_nb, self.ppe)], rng.integers(0, n, self.ppe))
            keep = i != j
            i, j = i[keep], j[keep]
            t = 2 * np.exp(-((R[i] - R[j]) ** 2).mean(1) / (2 * self.bw ** 2)) - 1
            for s in range(0, len(i), 4096):
                ii, jj, tt = i[s:s + 4096], j[s:s + 4096], t[s:s + 4096, None]
                q, kk = self._join(X[ii], Shat[ii] @ P), self._join(X[jj], Skey[jj] @ P)
                nq = np.linalg.norm(q, axis=1, keepdims=True) + 1e-8
                nk = np.linalg.norm(kk, axis=1, keepdims=True) + 1e-8
                uq, uk = q / nq, kk / nk
                c = (uq * uk).sum(1, keepdims=True)
                g = 2 * (c - tt) / len(ii)
                gq, gk = g * (uk - c * uq) / nq, g * (uq - c * uk) / nk
                if self.combine == "concat":
                    gq, gk = gq[:, d:], gk[:, d:]
                gP = Shat[ii].T @ gq + Skey[jj].T @ gk + self.l2 * P
                step += 1
                m = 0.9 * m + 0.1 * gP
                v = 0.999 * v + 0.001 * gP ** 2
                P -= self.lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        self.P_ = P
        self.keys_ = _unit(self._join(X, Skey @ P))
        return self

    def _join(self, X, SP):
        return np.hstack([X, SP]) if self.combine == "concat" else X + SP

    def query(self, X):
        return _unit(self._join(X, (self.pred_.transform(X) * self.pred_.scale_) @ self.P_))

    def shift_share(self, X) -> float:
        """Median of |s_hat P| / |x|: how far the success projection moves a query."""
        sh = (self.pred_.transform(X) * self.pred_.scale_) @ self.P_
        return float(np.median(np.linalg.norm(sh, axis=1) / np.linalg.norm(X, axis=1)))


class AdditiveSpaceRouter(QualityRouter):
    def __init__(self, k: int = 32, shrink: float = 32.0, temperature: float = 0.05, symmetric: bool = False,
                 level: str = "source", combine: str = "add"):
        super().__init__(TokenModel("knn"))
        self.k, self.shrink, self.temperature, self.symmetric, self.level = k, shrink, temperature, symmetric, level
        self.combine = combine
        self.name = f"{combine}[k={k},s={shrink},{'sym' if symmetric else 'asym'},{level}]"

    def _fit_target(self, data: RouterData, Y: np.ndarray):
        X = data.emb_q if data.emb_q is not None else data.emb
        self.map_ = AdditiveSuccessMap(symmetric=self.symmetric, combine=self.combine).fit(X, success_criteria(data, Y), profiles(Y))
        self.inner_ = ResidualKNNRouter(k=self.k, temperature=self.temperature, shrink=self.shrink, level=self.level)
        self.inner_.fit(replace(data, emb=self.map_.keys_, emb_q=X, Q=Y))

    def _predict_target(self, data: RouterData):
        X = data.emb_q if data.emb_q is not None else data.emb
        return self.inner_.predict(replace(data, emb=self.map_.query(X), emb_q=X)).q, None


def additive_specs():
    from ..eval.experiment import RouterSpec

    out = []
    for comb in ("add", "concat"):
        for sym in (False, True):
            cfgs = [(lambda k=k, s=s, sym=sym, comb=comb: AdditiveSpaceRouter(k=k, shrink=s, symmetric=sym, combine=comb))
                    for k in (32, 96) for s in (8.0, 32.0)]
            out.append(RouterSpec(f"success_{comb}_{'sym' if sym else 'asym'}", False, cfgs,
                                  note="semantic embedding with a learned projection of multi-criteria success (added or concatenated)"))
    return out
