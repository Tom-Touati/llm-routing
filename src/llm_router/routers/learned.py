"""Learned per-prompt quality predictors on frozen sentence embeddings.

- KNNRouter: similarity-weighted neighbour quality, shrunk toward the arm mean. Also returns an
  uncertainty estimate used by the conservative ('accurate') mode.
- MLPRouter: one shared-trunk MLP predicting all arms (multi-output regression).
- MFRouter: RouteLLM-style matrix factorisation, score(x, a) = <v_a, P x> + b_a, trained with
  soft-label cross-entropy. Arms share structure, which helps arms with few labels.
- EnsembleRouter: average of members' predictions.
"""
from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPRegressor

from .base import QualityRouter, RouterData, nan_col_mean
from .tokens import TokenModel


class KNNRouter(QualityRouter):
    def __init__(self, k: int = 32, temperature: float = 0.05, shrink: float = 2.0, use_hand: bool = False,
                 ood_guard: bool = True):
        super().__init__(TokenModel("knn"))
        self.ood_guard = ood_guard
        self.k, self.temperature, self.shrink, self.use_hand = k, temperature, shrink, use_hand
        self.name = f"knn[k={k}]"

    def _fit_target(self, data, Y):
        self.emb_ = data.emb
        self.Y_ = Y
        self.prior_ = nan_col_mean(Y)

    def _predict_target(self, data):
        sims = data.emb @ self.emb_.T
        k = min(self.k, sims.shape[1])
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        s = np.take_along_axis(sims, nn, axis=1)
        w = np.exp((s - s.max(axis=1, keepdims=True)) / self.temperature)  # (n, k)
        q = np.empty((len(data), self.Y_.shape[1]))
        sd = np.empty_like(q)
        for a in range(self.Y_.shape[1]):
            y = self.Y_[nn, a]
            ok = np.isfinite(y)
            wa = np.where(ok, w, 0.0)
            ya = np.where(ok, y, 0.0)
            wsum = wa.sum(axis=1)
            # Normalise weights so that shrink is measured in "effective neighbours".
            n_eff = wsum ** 2 / np.maximum((wa ** 2).sum(axis=1), 1e-12)
            mean = (wa * ya).sum(axis=1) / np.maximum(wsum, 1e-12)
            q[:, a] = (n_eff * mean + self.shrink * self.prior_[a]) / (n_eff + self.shrink)
            sd[:, a] = np.sqrt(q[:, a] * (1 - q[:, a]) / (n_eff + self.shrink + 1))
        return q, sd


class MLPRouter(QualityRouter):
    def __init__(self, hidden: tuple[int, ...] = (256,), alpha: float = 1e-3, use_hand: bool = True, seed: int = 0,
                 ood_guard: bool = True):
        super().__init__(TokenModel("knn"))
        self.ood_guard = ood_guard
        self.hidden, self.alpha, self.use_hand, self.seed = hidden, alpha, use_hand, seed
        self.name = f"mlp{list(hidden)}"

    def _X(self, data):
        if not self.use_hand:
            return data.emb
        return np.hstack([data.emb, (data.hand - self.hmu_) / self.hsd_])

    def _fit_target(self, data, Y):
        self.hmu_, self.hsd_ = data.hand.mean(0), data.hand.std(0) + 1e-6
        self.fill_ = nan_col_mean(Y)
        # MLPRegressor cannot mask targets; fill missing with the arm mean (rare: judge gaps).
        Yf = np.where(np.isfinite(Y), Y, self.fill_)
        self.model_ = MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha, max_iter=300,
                                   early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                                   random_state=self.seed)
        self.model_.fit(self._X(data), Yf)

    def _predict_target(self, data):
        p = self.model_.predict(self._X(data))
        return np.atleast_2d(p).reshape(len(data), -1), None


class MFRouter(QualityRouter):
    def __init__(self, dim: int = 32, epochs: int = 60, lr: float = 3e-3, l2: float = 1e-4, batch: int = 256, seed: int = 0,
                 ood_guard: bool = True):
        super().__init__(TokenModel("knn"))
        self.ood_guard = ood_guard
        self.dim, self.epochs, self.lr, self.l2, self.batch, self.seed = dim, epochs, lr, l2, batch, seed
        self.name = f"mf[d={dim}]"

    def _fit_target(self, data, Y):
        rng = np.random.default_rng(self.seed)
        X = data.emb.astype(np.float64)
        n, d = X.shape
        A = Y.shape[1]
        P = rng.normal(0, 1 / np.sqrt(d), (d, self.dim))
        V = rng.normal(0, 1 / np.sqrt(self.dim), (A, self.dim))
        b = np.log(np.clip(nan_col_mean(Y), 1e-3, 1 - 1e-3) / (1 - np.clip(nan_col_mean(Y), 1e-3, 1 - 1e-3)))
        params = [P, V, b]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        mask = np.isfinite(Y)
        Yf = np.where(mask, Y, 0.0)
        step = 0
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for s in range(0, n, self.batch):
                idx = order[s : s + self.batch]
                x, y, mk = X[idx], Yf[idx], mask[idx]
                h = x @ P                         # (B, k)
                logits = h @ V.T + b              # (B, A)
                p = 1 / (1 + np.exp(-logits))
                g = (p - y) * mk / max(mk.sum(), 1)   # dL/dlogits, soft-label BCE
                gV = g.T @ h + self.l2 * V
                gh = g @ V
                gP = x.T @ gh + self.l2 * P
                gb = g.sum(0)
                step += 1
                for i, gr in enumerate((gP, gV, gb)):
                    m[i] = 0.9 * m[i] + 0.1 * gr
                    v[i] = 0.999 * v[i] + 0.001 * gr * gr
                    mh = m[i] / (1 - 0.9 ** step)
                    vh = v[i] / (1 - 0.999 ** step)
                    params[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
                P, V, b = params
        self.P_, self.V_, self.b_ = P, V, b

    def _predict_target(self, data):
        logits = (data.emb @ self.P_) @ self.V_.T + self.b_
        return 1 / (1 + np.exp(-logits)), None


class EnsembleRouter(QualityRouter):
    def __init__(self, members: list[QualityRouter], name: str | None = None, ood_guard: bool = True):
        super().__init__(TokenModel("knn"))
        self.ood_guard = ood_guard
        self.members = members
        self.name = name or "ensemble[" + "+".join(m.name for m in members) + "]"

    def _fit_target(self, data, Y):
        for mem in self.members:
            mem.arm_ids = list(data.arm_ids)
            mem._fit_target(data, Y)

    def _predict_target(self, data):
        outs = [mem._predict_target(data) for mem in self.members]
        q = np.mean([o[0] for o in outs], axis=0)
        stds = [o[1] for o in outs if o[1] is not None]
        spread = np.std([o[0] for o in outs], axis=0)
        sd = np.sqrt(np.mean(stds, axis=0) ** 2 + spread ** 2) if stds else spread
        return q, sd
