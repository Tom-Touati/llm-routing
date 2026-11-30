"""Very simple request detector: free-form requests any small model gets right ("create a list of 1-5 in python",
"reverse a string", "what is 12*7?", "make this sentence more polite: ...").

The router's training data grades code with hidden unit tests and draws questions from benchmarks, so it never saw
trivial free-form requests and routes anything code-shaped or unfamiliar to a stronger model. This detector flags them;
the policy in artifacts/router/simple.json then sends a flagged request to the cheapest model whose judged quality on
such requests is close to the best model's. Same model as the high-consequence and no-task detectors: a logistic
regression on the router's own question embedding (bge-small), optionally plus the hand features; numpy scoring.
Trained on judge-written simple requests against matched medium-difficulty requests on the same topics and ordinary
benchmark questions (scripts/simple_round.py).

    det = SimpleRequestDetector.load("artifacts/router/simple.pkl")
    p = det.score(emb, texts)     # (n,) P(very simple request)
    flagged = det.flag(emb, texts)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .consequence import ConsequenceDetector


@dataclass
class SimpleRequestDetector(ConsequenceDetector):
    """P(the request is very simple). Interface as ConsequenceDetector: fit / score / flag / save / load."""


class SimpleRequestPolicy:
    """Which model answers a flagged request: the use case is the nearest centroid (cosine on the L2-normalised
    bge-small embedding) of the development very simple requests; the arm is policy["by_use_case"][use case], else
    policy["default_arm"]. Reads the "policy" block of artifacts/router/simple.json."""

    def __init__(self, policy: dict):
        self.by_use_case = dict(policy.get("by_use_case", {}))
        self.default_arm = policy.get("default_arm", "qwen3-0.6b")
        self.applies_to = set(policy.get("applies_to", ["fast", "balanced"]))
        cents = policy.get("use_case_centroids") or {}
        self.use_cases = list(cents)
        C = np.asarray([cents[u] for u in self.use_cases], dtype=np.float32)
        self.centroids = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12) if len(C) else C

    @classmethod
    def load(cls, path: str | Path) -> "SimpleRequestPolicy":
        return cls(json.loads(Path(path).read_text()).get("policy", {}))

    def use_case(self, emb: np.ndarray) -> list[str | None]:
        E = np.atleast_2d(np.asarray(emb, dtype=np.float32))
        if not len(self.use_cases):
            return [None] * len(E)
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        return [self.use_cases[k] for k in np.argmax(E @ self.centroids.T, axis=1)]

    def arm(self, emb: np.ndarray) -> list[str]:
        return [self.by_use_case.get(u, self.default_arm) if u else self.default_arm for u in self.use_case(emb)]
