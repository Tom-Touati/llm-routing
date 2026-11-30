"""Local-density novelty score for unfamiliar questions (the best of five detectors on leave-one-dataset-out,
reports/remote/detectors.md):

    remoteness(x) = (1 - mean cosine similarity of x to its k nearest labelled questions)
                    / (1 - mean of those neighbours' own k-nearest similarity)

1 means "as close to the labelled set as labelled questions are to each other"; larger means further out.
"""
from __future__ import annotations

import numpy as np


class LocalDensity:
    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, E: np.ndarray) -> "LocalDensity":
        """E: unit-norm embeddings of the labelled questions. Stores each one's own k-nearest similarity (itself left out)."""
        self.E = E
        own = np.empty(len(E))
        for s in range(0, len(E), 512):
            S = E[s:s + 512] @ E.T
            S[np.arange(S.shape[0]), s + np.arange(S.shape[0])] = -1
            own[s:s + 512] = np.sort(S, axis=1)[:, -self.k:].mean(1)
        self.own = own
        return self

    @classmethod
    def from_arrays(cls, E: np.ndarray, own: np.ndarray, k: int = 5) -> "LocalDensity":
        m = cls(k)
        m.E, m.own = E, own
        return m

    def scores(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mean similarity to the k nearest labelled questions, remoteness), one per row of X."""
        sim, remote = np.empty(len(X)), np.empty(len(X))
        for s in range(0, len(X), 512):
            S = X[s:s + 512] @ self.E.T
            top = np.argsort(S, axis=1)[:, -self.k:]
            sim[s:s + 512] = np.take_along_axis(S, top, 1).mean(1)
            remote[s:s + 512] = (1 - sim[s:s + 512]) / np.maximum(1e-6, 1 - self.own[top].mean(1))
        return sim, remote

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.scores(X)[1]

    def threshold(self, X_familiar: np.ndarray, flag: float) -> float:
        """The score above which `flag` of familiar questions fall (the accepted false-alarm rate)."""
        return float(np.quantile(self.score(X_familiar), 1 - flag))
