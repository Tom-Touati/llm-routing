"""Routers that sit between topic routing (8 coarse groups) and per-question prediction.

The first 5-arm dev run showed per-question predictors from the embedding alone (kNN, MLP, MF)
do not beat trained topic routing at ~1.7k training questions: the topic table is a strong,
low-variance prior and the per-question signal is weak and noisy. These two families keep the
topic table as the backbone and add only low-variance refinements.

- TopicPlusRouter: per-arm soft logistic on [trained-topic probabilities, cheap question
  features (length, digits, code, keyword flags), topic x length interactions]. Captures
  "within a topic, longer / more numeric questions are harder" with few parameters.
- ClusterRouter: k-means over question embeddings (finer than topics); each cluster's per-arm
  success rate is shrunk toward its topic's rate (hierarchical smoothing), so small clusters
  fall back to topic routing.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .base import QualityRouter, RouterData
from .baselines import TopicModel, _predict_soft, _soft_logistic, topic_table
from .tokens import TokenModel


class TopicPlusRouter(QualityRouter):
    def __init__(self, C: float = 1.0, interactions: bool = True, topic_C: float = 1.0):
        super().__init__(TokenModel("knn"))
        self.C, self.interactions, self.topic_C = C, interactions, topic_C
        self.name = f"topic_plus[C={C},ix={int(interactions)}]"

    def _X(self, data: RouterData, P: np.ndarray) -> np.ndarray:
        H = (data.hand - self.hmu_) / self.hsd_
        parts = [P, H]
        if self.interactions:
            parts.append(P * H[:, :1])  # topic x log-length
            parts.append(P * H[:, 2:3])  # topic x digit ratio
        return np.hstack(parts)

    def _fit_target(self, data, Y):
        self.topic_ = TopicModel("trained", C=self.topic_C).fit(data)
        self.hmu_, self.hsd_ = data.hand.mean(0), data.hand.std(0) + 1e-6
        # Cross-fitted topic probabilities on the training side, so the arm models see the same
        # kind of (imperfect) topic estimate they will get at test time.
        P = np.zeros((len(data), len(self.topic_.classes_)))
        folds = np.arange(len(data)) % 5
        for k in range(5):
            tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            tm = TopicModel("trained", C=self.topic_C).fit(data.subset(tr))
            pk = tm.proba(data.subset(te))
            for j, c in enumerate(tm.classes_):
                P[te, self.topic_.classes_.index(c)] = pk[:, j]
        X = self._X(data, P)
        self.models_ = [_soft_logistic(X, Y[:, a], self.C) for a in range(Y.shape[1])]

    def _predict_target(self, data):
        X = self._X(data, self.topic_.proba(data))
        return np.column_stack([_predict_soft(m, X) for m in self.models_]), None


class ClusterRouter(QualityRouter):
    def __init__(self, n_clusters: int = 32, smoothing: float = 10.0, seed: int = 0):
        super().__init__(TokenModel("knn"))
        self.n_clusters, self.smoothing, self.seed = n_clusters, smoothing, seed
        self.ood_guard = True
        self.name = f"cluster[k={n_clusters},s={smoothing}]"

    def _fit_target(self, data, Y):
        self.km_ = KMeans(n_clusters=min(self.n_clusters, len(data) // 5), n_init=4, random_state=self.seed).fit(data.emb)
        self.topic_ = TopicModel("trained").fit(data)
        self.ttable_, self.global_ = topic_table(data, Y, self.topic_.classes_, smoothing=5.0)
        lab = self.km_.labels_
        P = self.topic_.proba(data)
        K = self.km_.n_clusters
        self.ctable_ = np.zeros((K, Y.shape[1]))
        self.cprior_ = np.zeros((K, Y.shape[1]))
        for c in range(K):
            m = lab == c
            prior = (P[m] @ self.ttable_).mean(0) if m.any() else self.global_
            Yc = Y[m]
            cnt = np.isfinite(Yc).sum(0)
            self.ctable_[c] = (np.nansum(Yc, 0) + self.smoothing * prior) / (cnt + self.smoothing)
            self.cprior_[c] = prior

    def _predict_target(self, data):
        lab = self.km_.predict(data.emb)
        # Blend the cluster estimate with this question's own topic estimate (small clusters and
        # questions far from their centroid lean on the topic table).
        topic_q = self.topic_.proba(data) @ self.ttable_
        d = np.linalg.norm(data.emb - self.km_.cluster_centers_[lab], axis=1)
        w = 1 / (1 + np.exp((d - np.median(d)) / (np.std(d) + 1e-6)))
        return w[:, None] * self.ctable_[lab] + (1 - w[:, None]) * topic_q, None
