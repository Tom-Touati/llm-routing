"""Shared data containers and the router interface.

Every router, basic or learned, answers the same question: for each prompt and each arm,
what quality (and, optionally, depth) should we expect? A separate TokenModel predicts output
length, which the CPU profile turns into latency. The routing *mode* then converts
(quality, latency) into a choice. Keeping these pieces separate is what makes the comparison
between routers fair: they share the decision rule and differ only in what they predict.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np


@dataclass
class RouterData:
    ids: np.ndarray                 # (n,)
    texts: list[str]                # route_text, the user's message
    use_case: np.ndarray            # (n,)
    source: np.ndarray              # (n,)
    emb: np.ndarray                 # (n, d) L2-normalised sentence embeddings
    hand: np.ndarray                # (n, h) hand-crafted features
    prompt_tokens: np.ndarray       # (n,)
    arm_ids: list[str]
    Q: np.ndarray | None = None     # (n, A) quality in [0, 1], NaN = missing
    D: np.ndarray | None = None     # (n, A) depth score in [0, 1] from the judge rubric, NaN = missing
    T: np.ndarray | None = None     # (n, A) output tokens actually generated
    conf: np.ndarray | None = None  # (n, A) mean token logprob of the generation (cascade signal)
    L: np.ndarray | None = None     # (n, A) realised latency in seconds on the CPU profile
    emb_q: np.ndarray | None = None  # question-only embedding when `emb` holds a richer representation;
                                     # topic classifiers always use it so the topic rival stays fixed

    def __len__(self) -> int:
        return len(self.ids)

    def subset(self, idx) -> "RouterData":
        idx = np.asarray(idx)
        take = lambda a: None if a is None else a[idx]
        return replace(
            self,
            ids=self.ids[idx], texts=[self.texts[i] for i in idx], use_case=self.use_case[idx],
            source=self.source[idx], emb=self.emb[idx], hand=self.hand[idx],
            prompt_tokens=self.prompt_tokens[idx], Q=take(self.Q), D=take(self.D), T=take(self.T),
            conf=take(self.conf), L=take(self.L), emb_q=take(self.emb_q),
        )

    def select_arms(self, arm_ids: list[str]) -> "RouterData":
        cols = [self.arm_ids.index(a) for a in arm_ids]
        take = lambda a: None if a is None else a[:, cols]
        return replace(self, arm_ids=list(arm_ids), Q=take(self.Q), D=take(self.D), T=take(self.T),
                       conf=take(self.conf), L=take(self.L))


@dataclass
class Prediction:
    q: np.ndarray                    # (n, A) expected quality
    tokens: np.ndarray               # (n, A) expected output tokens
    q_std: np.ndarray | None = None  # (n, A) uncertainty of q, used by the conservative mode
    depth: np.ndarray | None = None  # (n, A) expected depth score
    extras: dict = field(default_factory=dict)


class QualityRouter:
    name: str = "router"
    uses_true_use_case = False  # True only for the oracle-category baseline (reported as such)

    def __init__(self, token_model=None):
        from .tokens import TokenModel

        self.token_model = token_model or TokenModel("knn")
        self.arm_ids: list[str] = []
        self._depth_router: "QualityRouter | None" = None

    # Subclasses implement these two on a single target matrix Y (n, A) with NaN = missing.
    def _fit_target(self, data: RouterData, Y: np.ndarray):
        raise NotImplementedError

    def _predict_target(self, data: RouterData) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError

    def clone(self) -> "QualityRouter":
        import copy

        return copy.deepcopy(self)

    ood_guard: bool = False

    def fit(self, data: RouterData) -> "QualityRouter":
        self.arm_ids = list(data.arm_ids)
        self._fit_target(data, data.Q)
        if data.D is not None and np.isfinite(data.D).any():
            from .tokens import TokenModel

            self._depth_router = self.clone()            # predicts depth only: no lengths, no guard of its own
            self._depth_router._depth_router, self._depth_router.token_model = None, TokenModel("mean")
            self._depth_router._fit_target(data, data.D)
        if data.T is not None:
            self.token_model.fit(data)
        if self.ood_guard:
            self._fit_ood(data)
        return self

    # --- out-of-distribution guard -------------------------------------------------------
    # A prompt unlike anything in training gets a prediction shrunk toward the arm averages,
    # so routing degrades gracefully to "best single arm for this mode" instead of trusting an
    # extrapolation. The gate is calibrated on training data only: s0 is a low quantile of
    # each training prompt's nearest-neighbour similarity.
    def _fit_ood(self, data: RouterData, max_ref: int = 20000, seed: int = 0):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(data), min(len(data), max_ref), replace=False)
        self.ood_ref_ = data.emb[idx].astype(np.float16)   # unit-norm embeddings: half precision is plenty
        ref = self.ood_ref_.astype(np.float32)
        probe = ref[: min(2000, len(idx))]
        sims = probe @ ref.T
        sims[np.arange(len(probe)), np.arange(len(probe))] = -np.inf
        nn = sims.max(axis=1)
        self.ood_s0_ = float(np.quantile(nn, 0.02))
        self.ood_tau_ = float(max(0.01, (np.quantile(nn, 0.5) - self.ood_s0_) / 3))
        self.ood_prior_q_ = nan_col_mean(data.Q)
        self.ood_prior_d_ = nan_col_mean(data.D) if data.D is not None else None

    def ood_gate(self, data: RouterData) -> np.ndarray | None:
        if not self.ood_guard or not hasattr(self, "ood_ref_"):
            return None
        if getattr(self, "_ood_ref32", None) is None:           # float32 copy, made once per process (not pickled)
            self._ood_ref32 = self.ood_ref_.astype(np.float32).T
        maxsim = (data.emb @ self._ood_ref32).max(axis=1)
        return 1 / (1 + np.exp(-(maxsim - self.ood_s0_) / self.ood_tau_))

    def _ood_fallback(self, data: RouterData) -> np.ndarray:
        """Prediction used for prompts unlike the training data (default: per-arm averages)."""
        return np.tile(self.ood_prior_q_, (len(data), 1))

    def predict(self, data: RouterData) -> Prediction:
        q, q_std = self._predict_target(data)
        depth = self._depth_router._predict_target(data)[0] if self._depth_router is not None else None
        g = self.ood_gate(data)
        extras = {}
        if g is not None:
            gg = g[:, None]
            q = gg * q + (1 - gg) * self._ood_fallback(data)
            if depth is not None and self.ood_prior_d_ is not None:
                depth = gg * depth + (1 - gg) * self.ood_prior_d_[None, :]
            q_std = (q_std if q_std is not None else 0.0) + (1 - gg) * 0.25
            extras["in_distribution"] = g
        tokens = self.token_model.predict(data)
        if g is not None and getattr(self.token_model, "global_", None) is not None:
            tokens = np.expm1(g[:, None] * np.log1p(tokens) + (1 - g[:, None]) * self.token_model.global_[None, :])
        return Prediction(q=np.clip(q, 0, 1), tokens=tokens, q_std=q_std,
                          depth=None if depth is None else np.clip(depth, 0, 1), extras=extras)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_ood_ref32", None)
        return state

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "QualityRouter":
        with open(path, "rb") as f:
            return pickle.load(f)


def nan_col_mean(Y: np.ndarray, default: float = 0.5) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        m = np.nanmean(np.where(np.isfinite(Y), Y, np.nan), axis=0)
    return np.where(np.isfinite(m), m, default)
