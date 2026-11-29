"""Topic-residual routers: keep topic routing as the backbone, learn only what it misses.

Routing depends only on *differences* between models for a prompt, and topic routing already
captures the between-topic part of those differences. These routers predict the residual
r(x, a) = y(x, a) - topic_estimate(x, a) from the question and add a shrunk version back:

    q(x, a) = topic_estimate(x, a) + r_hat(x, a)

Training residuals use cross-fitted topic estimates (each training prompt's topic estimate comes
from a topic model that did not see it), so the residual model learns the same kind of error it
will meet at test time. With `relative=True` the per-prompt mean residual over models is removed
before fitting: a shift shared by all models never changes the choice, so it is noise for routing.

- ResidualKNNRouter  : similarity-weighted neighbour residuals, shrunk by effective neighbours
- ResidualRidgeRouter: ridge on [embedding, topic probabilities, hand features] -> residuals
- ResidualMLPRouter  : one multi-output MLP on the same features -> residuals of all models
- ResidualGBMRouter  : gradient-boosted trees per model on [embedding PCA, topic probs, hand]
- StackRouter        : non-negative per-model blend of member routers, weights fitted on
                       cross-fitted member predictions (stacking)
"""
from __future__ import annotations

import numpy as np

from .base import QualityRouter, RouterData, nan_col_mean
from .baselines import TopicModel, topic_table
from .tokens import TokenModel


def _folds(n: int, k: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n) % k


def _as_level(data: RouterData, level: str) -> RouterData:
    """'use_case' = the 8 topics; 'source' = the finer task type (which dataset family a request
    resembles). A classifier on the finer labels is just as deployable as the topic classifier."""
    from dataclasses import replace

    return data if level == "use_case" else replace(data, use_case=np.asarray(data.source))


def fine_table(data: RouterData, Y: np.ndarray, classes: list[str], smoothing: float, parent_smoothing: float = 5.0):
    """Per-task-type table shrunk toward its parent topic's row (hierarchical smoothing)."""
    uc, src = np.asarray(data.use_case, dtype=str), np.asarray(data.source, dtype=str)
    parents = sorted(set(uc))
    ptab, glob = topic_table(data, Y, parents, parent_smoothing)
    T = np.empty((len(classes), Y.shape[1]))
    for k, c in enumerate(classes):
        m = src == c
        par = ptab[parents.index(uc[m][0])] if m.any() else glob
        cnt = np.isfinite(Y[m]).sum(0)
        T[k] = (np.nansum(Y[m], 0) + smoothing * par) / (cnt + smoothing)
    return T


class FineTopicRouter(QualityRouter):
    """Topic routing with a finer taxonomy: a classifier over task types (20) instead of topics (8),
    each task type's table row shrunk toward its topic's row."""

    def __init__(self, smoothing: float = 10.0, C: float = 3.0):
        super().__init__(TokenModel("mean"))
        self.smoothing, self.C = smoothing, C
        self.name = f"fine_topic[s={smoothing},C={C}]"

    def _fit_target(self, data, Y):
        self.tm_ = TopicModel("trained", C=self.C).fit(_as_level(data, "source"))
        self.table_ = fine_table(data, Y, self.tm_.classes_, self.smoothing)

    def _predict_target(self, data):
        return self.tm_.proba(data) @ self.table_, None


class _TopicBase:
    """Topic estimate b(x) = P(topic | x) @ table, with cross-fitted values for the training rows."""

    def __init__(self, C: float = 1.0, smoothing: float = 5.0, folds: int = 5, level: str = "use_case"):
        self.C, self.smoothing, self.folds, self.level = C, smoothing, folds, level

    def _table(self, data, Y, classes):
        if self.level == "source":
            return fine_table(data, Y, classes, max(self.smoothing, 10.0))
        return topic_table(data, Y, classes, self.smoothing)[0]

    def fit(self, data: RouterData, Y: np.ndarray):
        self.tm_ = TopicModel("trained", C=self.C).fit(_as_level(data, self.level))
        self.table_ = self._table(data, Y, self.tm_.classes_)
        n, K = len(data), len(self.tm_.classes_)
        self.oof_P_ = np.zeros((n, K))
        self.oof_b_ = np.zeros_like(Y, dtype=float)
        f = _folds(n, self.folds)
        for k in range(self.folds):
            tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
            sub = data.subset(tr)
            tm = TopicModel("trained", C=self.C).fit(_as_level(sub, self.level))
            tab = self._table(sub, Y[tr], tm.classes_)
            p = tm.proba(data.subset(te))
            P = np.zeros((len(te), K))
            for j, c in enumerate(tm.classes_):
                P[:, self.tm_.classes_.index(c)] = p[:, j]
            T = np.zeros((K, Y.shape[1]))
            for j, c in enumerate(tm.classes_):
                T[self.tm_.classes_.index(c)] = tab[j]
            missing = [c for c in self.tm_.classes_ if c not in tm.classes_]
            for c in missing:
                T[self.tm_.classes_.index(c)] = nan_col_mean(Y[tr])
            self.oof_P_[te] = P
            self.oof_b_[te] = P @ T
        return self

    def proba(self, data):
        return self.tm_.proba(data)

    def predict(self, data):
        return self.proba(data) @ self.table_


def _residuals(Y, b, relative):
    R = Y - b
    if relative:
        R = R - np.nanmean(R, axis=1, keepdims=True)
    return R


class _ResidualBase(QualityRouter):
    relative = True
    scale = 1.0
    level = "use_case"

    def _fit_target(self, data, Y):
        self.base_ = _TopicBase(level=self.level).fit(data, Y)
        R = _residuals(Y, self.base_.oof_b_, self.relative)
        self._fit_residual(data, self.base_.oof_P_, R)

    def _ood_fallback(self, data):
        return self.base_.predict(data)

    def _predict_target(self, data):
        P = self.base_.proba(data)
        b = P @ self.base_.table_
        return b + self.scale * self._predict_residual(data, P), None


def _hand_z(data, mu=None, sd=None):
    if mu is None:
        mu, sd = data.hand.mean(0), data.hand.std(0) + 1e-6
    return (data.hand - mu) / sd, mu, sd


class ResidualKNNRouter(_ResidualBase):
    def __init__(self, k: int = 64, temperature: float = 0.05, shrink: float = 16.0, relative: bool = True,
                 level: str = "use_case", gate: float | None = None, gate_width: float = 0.02):
        super().__init__(TokenModel("knn"))
        self.k, self.temperature, self.shrink, self.relative, self.level = k, temperature, shrink, relative, level
        # gate: neighbour corrections are applied only when the closest training question is at least this
        # similar (smooth step); otherwise the router is exactly the (fine) topic router. Fixed, not tuned:
        # validation is in-distribution and cannot see the out-of-distribution cost the gate protects against.
        self.gate, self.gate_width = gate, gate_width
        self.ood_guard = True
        self.name = f"resid_knn[k={k},t={temperature},s={shrink},rel={int(relative)},{level}" + (f",gate={gate}]" if gate else "]")

    def _fit_residual(self, data, P, R):
        self.emb_, self.R_ = data.emb, np.where(np.isfinite(R), R, 0.0)

    def _predict_residual(self, data, P):
        sims = data.emb @ self.emb_.T
        k = min(self.k, sims.shape[1])
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        s = np.take_along_axis(sims, nn, axis=1)
        w = np.exp((s - s.max(axis=1, keepdims=True)) / self.temperature)
        n_eff = w.sum(1) ** 2 / np.maximum((w ** 2).sum(1), 1e-12)
        mean = np.einsum("nk,nka->na", w, self.R_[nn]) / w.sum(1, keepdims=True)
        r = (n_eff / (n_eff + self.shrink))[:, None] * mean
        if self.gate is not None:
            r = r / (1 + np.exp(-(s.max(axis=1) - self.gate) / self.gate_width))[:, None]
        return r


class ResidualRidgeRouter(_ResidualBase):
    def __init__(self, alpha: float = 30.0, relative: bool = True, scale: float = 1.0, level: str = "use_case"):
        super().__init__(TokenModel("knn"))
        self.alpha, self.relative, self.scale, self.level = alpha, relative, scale, level
        self.ood_guard = True
        self.name = f"resid_ridge[a={alpha},rel={int(relative)},sc={scale},{level}]"

    def _X(self, data, P):
        H, _, _ = _hand_z(data, self.hmu_, self.hsd_)
        return np.hstack([data.emb, P, 0.3 * H])

    def _fit_residual(self, data, P, R):
        from sklearn.linear_model import Ridge

        _, self.hmu_, self.hsd_ = _hand_z(data)
        X = self._X(data, P)
        R = np.where(np.isfinite(R), R, 0.0)
        self.m_ = Ridge(alpha=self.alpha).fit(X, R)

    def _predict_residual(self, data, P):
        return self.m_.predict(self._X(data, P))


class ResidualMLPRouter(_ResidualBase):
    def __init__(self, hidden: tuple[int, ...] = (128,), alpha: float = 1e-2, relative: bool = True,
                 scale: float = 1.0, seeds: int = 3):
        super().__init__(TokenModel("knn"))
        self.hidden, self.alpha, self.relative, self.scale, self.seeds = hidden, alpha, relative, scale, seeds
        self.ood_guard = True
        self.name = f"resid_mlp[h={hidden},a={alpha},sc={scale}]"

    def _X(self, data, P):
        H, _, _ = _hand_z(data, self.hmu_, self.hsd_)
        return np.hstack([data.emb * 4.0, P, 0.5 * H])

    def _fit_residual(self, data, P, R):
        from sklearn.neural_network import MLPRegressor

        _, self.hmu_, self.hsd_ = _hand_z(data)
        X = self._X(data, P)
        R = np.where(np.isfinite(R), R, 0.0)
        self.ms_ = [MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha, learning_rate_init=1e-3, max_iter=200,
                                 early_stopping=True, validation_fraction=0.15, n_iter_no_change=10,
                                 random_state=s).fit(X, R) for s in range(self.seeds)]

    def _predict_residual(self, data, P):
        X = self._X(data, P)
        return np.mean([m.predict(X) for m in self.ms_], axis=0)


class ResidualGBMRouter(_ResidualBase):
    def __init__(self, min_leaf: int = 60, lr: float = 0.05, iters: int = 150, pca: int = 32, relative: bool = True):
        super().__init__(TokenModel("knn"))
        self.min_leaf, self.lr, self.iters, self.pca, self.relative = min_leaf, lr, iters, pca, relative
        self.ood_guard = True
        self.name = f"resid_gbm[leaf={min_leaf},lr={lr},it={iters}]"

    def _X(self, data, P):
        Z = (data.emb - self.mu_) @ self.V_
        return np.hstack([Z, P, data.hand])

    def _fit_residual(self, data, P, R):
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.mu_ = data.emb.mean(0)
        _, _, Vt = np.linalg.svd(data.emb - self.mu_, full_matrices=False)
        self.V_ = Vt[: self.pca].T
        X = self._X(data, P)
        self.ms_ = []
        for a in range(R.shape[1]):
            ok = np.isfinite(R[:, a])
            self.ms_.append(HistGradientBoostingRegressor(learning_rate=self.lr, max_iter=self.iters, max_depth=3,
                                                          min_samples_leaf=self.min_leaf, l2_regularization=1.0,
                                                          random_state=0).fit(X[ok], R[ok, a]))

    def _predict_residual(self, data, P):
        X = self._X(data, P)
        return np.column_stack([m.predict(X) for m in self.ms_])


class StackRouter(QualityRouter):
    """Per-model non-negative blend of members (weights sum to 1), fitted on cross-fitted member
    predictions of relative quality, so a member only gets weight for signal that generalises."""

    def __init__(self, makers: list, names: list[str], folds: int = 4, name: str = "stack"):
        super().__init__(TokenModel("knn"))
        self.makers, self.member_names, self.folds = makers, names, folds
        self.ood_guard = False
        self.name = name

    def _fit_target(self, data, Y):
        from scipy.optimize import nnls

        n, A = Y.shape
        M = len(self.makers)
        oof = np.zeros((M, n, A))
        f = _folds(n, self.folds, seed=1)
        for k in range(self.folds):
            tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
            for m, mk in enumerate(self.makers):
                oof[m, te] = mk().fit(data.subset(tr)).predict(data.subset(te)).q
        Yz = np.where(np.isfinite(Y), Y, np.nan)
        rel = lambda Z: Z - np.nanmean(Z, axis=-1, keepdims=True)
        Yr = rel(Yz)
        Or = rel(oof)
        self.w_ = np.zeros((A, M))
        for a in range(A):
            ok = np.isfinite(Yr[:, a])
            Xa = Or[:, ok, a].T
            # simplex constraint via a heavily weighted sum-to-one row
            Xa_ = np.vstack([Xa, 100 * np.ones((1, M))])
            ya_ = np.r_[Yr[ok, a], 100.0]
            w, _ = nnls(Xa_, ya_)
            self.w_[a] = w / max(w.sum(), 1e-9)
        self.members_ = [mk().fit(data) for mk in self.makers]

    def _predict_target(self, data):
        Ps = np.stack([m.predict(data).q for m in self.members_])  # (M, n, A)
        return np.einsum("am,mna->na", self.w_, Ps), None

    def weights(self) -> dict:
        return {a: dict(zip(self.member_names, map(float, w))) for a, w in zip(self.arm_ids, self.w_)}


def _ridgelen(r):
    r.token_model = TokenModel("ridge")
    r.name += "+ridgelen"
    return r


def residual_specs():
    from ..eval.experiment import RouterSpec
    from .baselines import TopicRouter
    from .hybrid import ClusterRouter
    from .learned import KNNRouter

    stack_members = [
        ("topic", lambda: TopicRouter("trained", smoothing=5.0, C=3.0)),
        ("knn", lambda: KNNRouter(k=64, temperature=0.1, shrink=32.0, prior="topic")),
        ("cluster", lambda: ClusterRouter(n_clusters=64, smoothing=20.0)),
        ("resid_knn", lambda: ResidualKNNRouter(k=64, temperature=0.05, shrink=16.0)),
        ("resid_ridge", lambda: ResidualRidgeRouter(alpha=100.0)),
    ]
    return [
        RouterSpec("resid_knn", False, [lambda k=k, s=s: ResidualKNNRouter(k=k, temperature=0.05, shrink=s)
                                        for k in (32, 96) for s in (8.0, 32.0)],
                   note="topic estimate + shrunk neighbour residuals"),
        RouterSpec("resid_ridge", False, [lambda a=a: ResidualRidgeRouter(alpha=a) for a in (30.0, 100.0, 300.0)],
                   note="topic estimate + ridge residual on [embedding, topic probs, hand features]"),
        RouterSpec("resid_mlp", False, [lambda a=a, sc=sc: ResidualMLPRouter(alpha=a, scale=sc) for a in (1e-2, 1e-1) for sc in (0.5, 1.0)],
                   note="topic estimate + MLP residual (MLP on top of the semantic + topic embedding)"),
        RouterSpec("resid_gbm", False, [lambda l=l: ResidualGBMRouter(min_leaf=l) for l in (40, 120)],
                   note="topic estimate + boosted-tree residual"),
        RouterSpec("fine_topic", False, [lambda s=s, c=c: FineTopicRouter(smoothing=s, C=c) for s in (5.0, 20.0) for c in (1.0, 3.0)],
                   note="topic routing over 20 task types (hierarchically smoothed toward the 8 topics)"),
        RouterSpec("fine_resid_ridge", False, [lambda a=a: ResidualRidgeRouter(alpha=a, level="source") for a in (100.0, 300.0)],
                   note="fine-topic estimate + ridge residual"),
        RouterSpec("fine_resid_knn", False, [lambda k=k, s=s: ResidualKNNRouter(k=k, temperature=0.05, shrink=s, level="source")
                                             for k in (32, 96) for s in (8.0, 32.0)],
                   note="fine-topic estimate + neighbour residuals"),
        RouterSpec("fine_resid_knn_gated", False, [lambda k=k, s=s: ResidualKNNRouter(k=k, temperature=0.05, shrink=s, level="source", gate=0.85)
                                                   for k in (32, 96) for s in (8.0, 32.0)],
                   note="fine_resid_knn whose corrections switch off when no training question is >= 0.85 similar"),
        RouterSpec("fine_resid_knn_ridgelen", False, [lambda k=k, s=s: _ridgelen(ResidualKNNRouter(k=k, temperature=0.05, shrink=s, level="source"))
                                                      for k in (32, 96) for s in (8.0, 32.0)],
                   note="fine_resid_knn with the ridge answer-length model"),
        RouterSpec("stack", False, [lambda: StackRouter([m for _, m in stack_members], [n for n, _ in stack_members])],
                   note="stacked blend of topic, knn, cluster, resid_knn, resid_ridge"),
    ]
