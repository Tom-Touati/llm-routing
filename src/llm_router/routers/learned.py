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
from .baselines import TopicModel, topic_table
from .tokens import TokenModel


class KNNRouter(QualityRouter):
    """prior='topic': neighbours are shrunk toward the *topic-level* estimate of a trained topic
    classifier instead of the global arm mean. With few or dissimilar neighbours the router
    therefore behaves like topic routing, and departs from it only where similar past prompts
    show a different pattern (e.g. easy vs hard maths)."""

    def __init__(self, k: int = 32, temperature: float = 0.05, shrink: float = 2.0, use_hand: bool = False,
                 ood_guard: bool = True, prior: str = "topic"):
        super().__init__(TokenModel("knn"))
        self.ood_guard = ood_guard
        self.k, self.temperature, self.shrink, self.use_hand, self.prior = k, temperature, shrink, use_hand, prior
        self.name = f"knn[k={k},prior={prior}]"

    def _fit_target(self, data, Y):
        self.emb_ = data.emb
        self.Y_ = Y
        self.prior_ = nan_col_mean(Y)
        if self.prior == "topic":
            self.topic_ = TopicModel("trained").fit(data)
            self.topic_table_, _ = topic_table(data, Y, self.topic_.classes_, smoothing=5.0)

    def _ood_fallback(self, data):
        # Unfamiliar prompt: fall back to topic routing's estimate, never below it.
        if self.prior == "topic" and hasattr(self, "topic_"):
            return self.topic_.proba(data) @ self.topic_table_
        return super()._ood_fallback(data)

    def _predict_target(self, data):
        sims = data.emb @ self.emb_.T
        k = min(self.k, sims.shape[1])
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        s = np.take_along_axis(sims, nn, axis=1)
        w = np.exp((s - s.max(axis=1, keepdims=True)) / self.temperature)  # (n, k)
        q = np.empty((len(data), self.Y_.shape[1]))
        sd = np.empty_like(q)
        rows = getattr(self, "prior_rows_", None)
        if rows is not None:
            prior, self.prior_rows_ = rows, None
        else:
            prior = (self.topic_.proba(data) @ self.topic_table_) if self.prior == "topic" else np.tile(self.prior_, (len(data), 1))
        for a in range(self.Y_.shape[1]):
            y = self.Y_[nn, a]
            ok = np.isfinite(y)
            wa = np.where(ok, w, 0.0)
            ya = np.where(ok, y, 0.0)
            wsum = wa.sum(axis=1)
            # Normalise weights so that shrink is measured in "effective neighbours".
            n_eff = wsum ** 2 / np.maximum((wa ** 2).sum(axis=1), 1e-12)
            mean = (wa * ya).sum(axis=1) / np.maximum(wsum, 1e-12)
            q[:, a] = (n_eff * mean + self.shrink * prior[:, a]) / (n_eff + self.shrink)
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


def _with_emb(data, emb):
    from dataclasses import replace

    return replace(data, emb=emb.astype(np.float32))


class AbilityKNNRouter(QualityRouter):
    """kNN in a learned *ability space* instead of the raw semantic space.

    A matrix-factorisation model (as in RouteLLM / EmbedLLM) learns a projection P of the question
    embedding such that <P x, v_model> predicts whether each model answers correctly. Two questions
    are then close when the models are expected to succeed or fail on them in the same way, not
    merely when they are about the same thing. Neighbours are found by cosine similarity of P x;
    their observed outcomes are shrunk toward a topic-level prior computed from the semantic view.
    """

    def __init__(self, dim: int = 32, k: int = 32, temperature: float = 0.05, shrink: float = 2.0,
                 epochs: int = 60, ood_guard: bool = True, projector: str = "mf"):
        super().__init__(TokenModel("knn"))
        self.ood_guard = ood_guard
        self.dim, self.k, self.temperature, self.shrink, self.epochs = dim, k, temperature, shrink, epochs
        self.projector = projector  # 'mf': linear projection; 'mlp': hidden layer of an MLP success predictor
        self.name = f"ability_knn[{projector},d={dim},k={k}]"

    def _project(self, emb):
        if self.projector == "mlp":
            m = self.mlp_.model_
            h = np.maximum(emb @ m.coefs_[0] + m.intercepts_[0], 0.0)  # ReLU hidden layer = learned ability features
        else:
            h = emb @ self.mf_.P_
        return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-8)

    def _fit_target(self, data, Y):
        if self.projector == "mlp":
            self.mlp_ = MLPRouter(hidden=(self.dim,), alpha=1e-3, use_hand=False, ood_guard=False)
            self.mlp_.arm_ids = list(data.arm_ids)
            self.mlp_._fit_target(data, Y)
        else:
            self.mf_ = MFRouter(dim=self.dim, epochs=self.epochs, ood_guard=False)
            self.mf_.arm_ids = list(data.arm_ids)
            self.mf_._fit_target(data, Y)
        self.topic_ = TopicModel("trained").fit(data)
        self.topic_table_, _ = topic_table(data, Y, self.topic_.classes_, smoothing=5.0)
        self.knn_ = KNNRouter(k=self.k, temperature=self.temperature, shrink=self.shrink, ood_guard=False, prior="global")
        self.knn_.arm_ids = list(data.arm_ids)
        self.knn_._fit_target(_with_emb(data, self._project(data.emb)), Y)

    def _predict_target(self, data):
        self.knn_.prior_rows_ = self.topic_.proba(data) @ self.topic_table_
        return self.knn_._predict_target(_with_emb(data, self._project(data.emb)))
