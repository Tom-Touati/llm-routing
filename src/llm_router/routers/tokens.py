"""Output-length predictor. Latency = CPU profile applied to (prompt tokens, predicted output tokens)."""
from __future__ import annotations

import numpy as np


class TokenModel:
    """kind='mean': per-arm median length (what a basic system knows).
    kind='knn': median of nearest neighbours' lengths (prompt-aware).
    kind='ridge': per-arm ridge on [embedding, hand features, log prompt tokens] in log space.
    kind='blend': average of 'knn' and 'ridge' in log space."""

    def __init__(self, kind: str = "knn", k: int = 25):
        self.kind, self.k = kind, k

    def fit(self, data) -> "TokenModel":
        T = np.asarray(data.T, dtype=float)
        self.logT = np.log1p(np.where(np.isfinite(T), T, np.nan))
        with np.errstate(all="ignore"):
            self.global_ = np.nanmedian(self.logT, axis=0)
        self.global_ = np.where(np.isfinite(self.global_), self.global_, np.log1p(200))
        # unit-norm embeddings stored in half precision (the artifact ships them); similarities computed in float32
        self.emb = data.emb.astype(np.float16) if self.kind in ("knn", "blend") else None
        if self.kind in ("ridge", "blend"):
            from sklearn.linear_model import Ridge

            X = self._X(data, fit=True)
            Yl = np.where(np.isfinite(self.logT), self.logT, self.global_[None, :])
            self.ridge_ = Ridge(alpha=10.0).fit(X, Yl)
        return self

    def _X(self, data, fit: bool = False):
        H = np.asarray(data.hand, dtype=float)
        if fit:
            self.hmu_, self.hsd_ = H.mean(0), H.std(0) + 1e-6
        pt = np.log1p(np.asarray(data.prompt_tokens, dtype=float))[:, None]
        return np.hstack([data.emb, 0.3 * (H - self.hmu_) / self.hsd_, pt])

    def _ref32(self) -> np.ndarray:
        """float32 copy of the stored half-precision embeddings, made once per process (not pickled)."""
        if getattr(self, "_emb32", None) is None:
            self._emb32 = self.emb.astype(np.float32).T
        return self._emb32

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_emb32", None)
        return state

    def _knn_log(self, data):
        sims = data.emb @ self._ref32()
        k = min(self.k, sims.shape[1])
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        out = np.empty((len(data), self.logT.shape[1]))
        for a in range(self.logT.shape[1]):
            with np.errstate(all="ignore"):
                med = np.nanmedian(self.logT[nn, a], axis=1)
            out[:, a] = np.where(np.isfinite(med), med, self.global_[a])
        return out

    def predict(self, data) -> np.ndarray:
        n = len(data)
        if self.kind == "ridge":
            return np.expm1(np.clip(self.ridge_.predict(self._X(data)), 0, None))
        if self.kind == "blend":
            return np.expm1(np.clip(0.5 * self.ridge_.predict(self._X(data)) + 0.5 * self._knn_log(data), 0, None))
        if self.kind == "mean" or getattr(self, "emb", None) is None:
            return np.tile(np.expm1(self.global_), (n, 1))
        sims = data.emb @ self._ref32()
        k = min(self.k, sims.shape[1])
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        out = np.empty((n, self.logT.shape[1]))
        for a in range(self.logT.shape[1]):
            vals = self.logT[nn, a]
            with np.errstate(all="ignore"):
                med = np.nanmedian(vals, axis=1)
            out[:, a] = np.where(np.isfinite(med), med, self.global_[a])
        return np.expm1(out)
