"""Output-length predictor. Latency = CPU profile applied to (prompt tokens, predicted output tokens)."""
from __future__ import annotations

import numpy as np


class TokenModel:
    """kind='mean': per-arm median length (what a basic system knows).
    kind='knn': median of nearest neighbours' lengths (prompt-aware)."""

    def __init__(self, kind: str = "knn", k: int = 25):
        self.kind, self.k = kind, k

    def fit(self, data) -> "TokenModel":
        T = np.asarray(data.T, dtype=float)
        self.logT = np.log1p(np.where(np.isfinite(T), T, np.nan))
        with np.errstate(all="ignore"):
            self.global_ = np.nanmedian(self.logT, axis=0)
        self.global_ = np.where(np.isfinite(self.global_), self.global_, np.log1p(200))
        self.emb = data.emb if self.kind == "knn" else None
        return self

    def predict(self, data) -> np.ndarray:
        n = len(data)
        if self.kind == "mean" or getattr(self, "emb", None) is None:
            return np.tile(np.expm1(self.global_), (n, 1))
        sims = data.emb @ self.emb.T
        k = min(self.k, sims.shape[1])
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        out = np.empty((n, self.logT.shape[1]))
        for a in range(self.logT.shape[1]):
            vals = self.logT[nn, a]
            with np.errstate(all="ignore"):
                med = np.nanmedian(vals, axis=1)
            out[:, a] = np.where(np.isfinite(med), med, self.global_[a])
        return np.expm1(out)
