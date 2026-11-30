"""High-consequence request detector: P(a wrong, incomplete or late answer would cause serious harm).

A logistic model on the router's own prompt embedding (the shipped bge-small vector the engine already computes),
optionally with the hand features. Trained on judge-rated requests (scripts/consequence.py). Scoring is plain numpy,
so the demo does not need scikit-learn at runtime.

    det = ConsequenceDetector.load("artifacts/router/consequence.pkl")
    p = det.score(emb)            # (n,) P(high consequence)
    flagged = det.flag(emb)       # p >= det.threshold
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..features import hand_features


@dataclass
class ConsequenceDetector:
    C: float = 1.0
    use_hand: bool = False
    threshold: float = 0.5
    coef: np.ndarray | None = None
    intercept: float = 0.0
    hand_mu: np.ndarray | None = None
    hand_sd: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def _features(self, emb: np.ndarray, texts: list[str] | None) -> np.ndarray:
        X = np.asarray(emb, dtype=np.float32)
        if not self.use_hand:
            return X
        if texts is None:
            raise ValueError("this detector uses hand features: pass the texts")
        H = hand_features(texts).astype(np.float32)
        if self.hand_mu is None:
            self.hand_mu, self.hand_sd = H.mean(0), H.std(0) + 1e-6
        return np.hstack([X, (H - self.hand_mu) / self.hand_sd])

    def fit(self, emb: np.ndarray, y: np.ndarray, texts: list[str] | None = None) -> "ConsequenceDetector":
        from sklearn.linear_model import LogisticRegression

        self.hand_mu = self.hand_sd = None
        X = self._features(emb, texts)
        lr = LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000).fit(X, np.asarray(y, int))
        self.coef, self.intercept = lr.coef_[0].astype(np.float32), float(lr.intercept_[0])
        return self

    def score(self, emb: np.ndarray, texts: list[str] | None = None) -> np.ndarray:
        z = self._features(emb, texts) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def flag(self, emb: np.ndarray, texts: list[str] | None = None) -> np.ndarray:
        return self.score(emb, texts) >= self.threshold

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> "ConsequenceDetector":
        with open(path, "rb") as fh:
            return pickle.load(fh)
