"""Basic routers. Each one is given the same training data, tuning budget and decision rule as
the learned routers, so the comparison measures what better prediction buys, not a straw man.

- ArmMeanRouter: no prompt information at all (every prompt gets the arm averages). Swept over
  the trade-off parameter it traces "always use arm X" and random mixes between arms.
- FeatureLogisticRouter('length' | 'keywords'): per-arm logistic regression on prompt length
  or on keyword/regex rule features, the usual heuristic routers made data-driven.
- CategoryTableRouter: classify the prompt into a use case, then use the train-set quality of
  each arm in that use case. 'zeroshot' = semantic-router style (nearest exemplar centroid);
  'true' = perfect intent classification, an upper bound for any category-based router.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .base import QualityRouter, RouterData, nan_col_mean
from .tokens import TokenModel


class ArmMeanRouter(QualityRouter):
    name = "arm_mean"

    def __init__(self):
        super().__init__(TokenModel("mean"))

    def _fit_target(self, data, Y):
        self.mean_ = nan_col_mean(Y)

    def _predict_target(self, data):
        return np.tile(self.mean_, (len(data), 1)), None


def _soft_logistic(X: np.ndarray, y: np.ndarray, C: float) -> LogisticRegression | float:
    """Logistic regression on soft labels in [0, 1]: each row appears as a positive with
    weight y and as a negative with weight 1 - y (exact soft-label cross-entropy)."""
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    if len(y) == 0:
        return 0.5
    if np.all(y >= 1 - 1e-9) or np.all(y <= 1e-9):
        return float(y.mean())
    Xd = np.vstack([X, X])
    yd = np.concatenate([np.ones(len(y)), np.zeros(len(y))])
    w = np.concatenate([y, 1 - y])
    keep = w > 0
    clf = LogisticRegression(C=C, max_iter=2000)
    clf.fit(Xd[keep], yd[keep], sample_weight=w[keep])
    return clf


def _predict_soft(model, X: np.ndarray) -> np.ndarray:
    if isinstance(model, float):
        return np.full(len(X), model)
    return model.predict_proba(X)[:, 1]


class FeatureLogisticRouter(QualityRouter):
    """Per-arm logistic regression on a chosen feature view.

    features: 'length'   -> log chars, log words
              'keywords' -> regex rule features + length (a tuned rule-based router)
              'emb'      -> sentence embedding
              'emb+hand' -> embedding + all hand features (a learned router, not a baseline)
    """

    def __init__(self, features: str = "length", C: float = 1.0, token_model: TokenModel | None = None):
        default_tokens = TokenModel("mean") if features in ("length", "keywords") else TokenModel("knn")
        super().__init__(token_model or default_tokens)
        self.features, self.C = features, C
        self.ood_guard = features in ("emb", "emb+hand")
        self.name = f"logreg[{features}]"

    def _X(self, data: RouterData) -> np.ndarray:
        if self.features == "length":
            return data.hand[:, :2]
        if self.features == "keywords":
            return data.hand
        if self.features == "emb":
            return data.emb
        if self.features == "emb+hand":
            return np.hstack([data.emb, data.hand])
        raise ValueError(self.features)

    def _fit_target(self, data, Y):
        X = self._X(data)
        self.scaler_ = StandardScaler().fit(X) if self.features in ("length", "keywords", "emb+hand") else None
        Xs = self.scaler_.transform(X) if self.scaler_ is not None else X
        self.models_ = [_soft_logistic(Xs, Y[:, a], self.C) for a in range(Y.shape[1])]

    def _predict_target(self, data):
        X = self._X(data)
        Xs = self.scaler_.transform(X) if self.scaler_ is not None else X
        return np.column_stack([_predict_soft(m, Xs) for m in self.models_]), None


def _q_emb(data: RouterData) -> np.ndarray:
    """Question-only embedding (falls back to `emb` when no richer representation is attached)."""
    q = getattr(data, "emb_q", None)
    return data.emb if q is None else q


class TopicModel:
    """Assigns each prompt a probability over topics (the 8 internal use cases).

    kind='zeroshot': nearest exemplar centroid (semantic-router style; no labelled data)
    kind='trained' : logistic regression on embeddings, trained on the labelled topics (production-style)
    kind='gold'    : the true topic (upper bound for any topic router; not deployable)
    """

    def __init__(self, kind: str = "trained", centroids: dict | None = None, C: float = 1.0,
                 external: dict | None = None):
        self.kind, self.centroids, self.C, self.external = kind, centroids, C, external

    def fit(self, data: RouterData) -> "TopicModel":
        self.classes_ = sorted(set(map(str, data.use_case)))
        if self.kind == "trained":
            self.clf_ = LogisticRegression(C=self.C, max_iter=3000).fit(_q_emb(data), np.asarray(data.use_case, dtype=str))
        elif self.kind == "zeroshot":
            if not self.centroids:
                raise ValueError("zeroshot topic model needs centroids")
        return self

    def proba(self, data: RouterData) -> np.ndarray:
        idx = {c: i for i, c in enumerate(self.classes_)}
        n, K = len(data), len(self.classes_)
        if self.kind == "trained":
            P = np.zeros((n, K))
            pp = self.clf_.predict_proba(_q_emb(data))
            for j, c in enumerate(self.clf_.classes_):
                P[:, idx[c]] = pp[:, j]
            return P
        if self.kind == "gold":
            labels = [str(u) for u in data.use_case]
        elif self.kind == "external":  # precomputed labels (e.g. Arch-Router); unknown / "other" -> uniform
            labels = [str(self.external.get(str(i), "other")) for i in data.ids]
        else:
            names = [k for k in self.centroids if k in idx]
            Cm = np.stack([self.centroids[k] for k in names])
            labels = [names[i] for i in np.argmax(_q_emb(data) @ Cm.T, axis=1)]
        P = np.full((n, K), 1.0 / K)
        for i, lab in enumerate(labels):
            if lab in idx:
                P[i] = 0.0
                P[i, idx[lab]] = 1.0
        return P

    def predict(self, data: RouterData) -> np.ndarray:
        return np.asarray(self.classes_)[np.argmax(self.proba(data), axis=1)]


def topic_table(data: RouterData, Y: np.ndarray, classes: list[str], smoothing: float) -> tuple[np.ndarray, np.ndarray]:
    """(K, A) per-topic mean quality from the training data's TRUE topics, smoothed toward the arm mean."""
    glob = nan_col_mean(Y)
    T = np.empty((len(classes), Y.shape[1]))
    uc = np.asarray(data.use_case, dtype=str)
    for k, c in enumerate(classes):
        Yc = Y[uc == c]
        cnt = np.isfinite(Yc).sum(axis=0)
        T[k] = (np.nansum(Yc, axis=0) + smoothing * glob) / (cnt + smoothing)
    return T, glob


class TopicRouter(QualityRouter):
    """Topic routing: recognise the prompt's topic, then use each arm's average quality on that
    topic (the "best model per task type" table). All variants share the same table, built from
    the training data's true topics; they differ only in how a new prompt's topic is recognised.
    Predictions mix the table rows by topic probability (soft), which is never worse than argmax
    in expectation and makes the trained variant as strong as it can be."""

    def __init__(self, kind: str = "trained", centroids: dict | None = None, smoothing: float = 5.0, C: float = 1.0,
                 external: dict | None = None, name: str | None = None):
        super().__init__(TokenModel("mean"))
        self.kind, self.smoothing = kind, smoothing
        self.topic = TopicModel(kind, centroids, C, external)
        self.uses_true_use_case = kind == "gold"
        self.name = name or f"topic[{kind}]"

    def _fit_target(self, data, Y):
        self.topic.fit(data)
        self.table_, self.global_ = topic_table(data, Y, self.topic.classes_, self.smoothing)

    def _predict_target(self, data):
        return self.topic.proba(data) @ self.table_, None


# Backwards-compatible name used in earlier reports.
CategoryTableRouter = TopicRouter
