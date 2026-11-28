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


class CategoryTableRouter(QualityRouter):
    """Category -> per-arm mean quality table (with smoothing toward the global arm mean).

    category_source='zeroshot' needs `centroids`: {category: unit vector} built from a handful
    of exemplar utterances per category (configs/use_cases.yaml), as semantic-router does.
    """

    def __init__(self, category_source: str = "zeroshot", centroids: dict[str, np.ndarray] | None = None,
                 smoothing: float = 5.0):
        super().__init__(TokenModel("mean"))
        self.category_source, self.centroids, self.smoothing = category_source, centroids, smoothing
        self.uses_true_use_case = category_source == "true"
        self.name = f"category[{category_source}]"

    def categorize(self, data: RouterData) -> np.ndarray:
        if self.category_source == "true":
            return np.asarray(data.use_case)
        names = list(self.centroids)
        C = np.stack([self.centroids[k] for k in names])
        return np.asarray(names)[np.argmax(data.emb @ C.T, axis=1)]

    def _fit_target(self, data, Y):
        cats = self.categorize(data)
        self.global_ = nan_col_mean(Y)
        self.table_ = {}
        for c in np.unique(cats):
            Yc = Y[cats == c]
            cnt = np.isfinite(Yc).sum(axis=0)
            s = np.nansum(Yc, axis=0)
            self.table_[c] = (s + self.smoothing * self.global_) / (cnt + self.smoothing)

    def _predict_target(self, data):
        cats = self.categorize(data)
        return np.stack([self.table_.get(c, self.global_) for c in cats]), None
