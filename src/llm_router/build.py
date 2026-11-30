"""Build the shipped router artifact from labelled data (scripts/build_artifact.py is the command line).

Recipe (one code path for the shipped artifact, the held-out score and the ablations):
  router      cluster router (k-means clusters shrunk toward the topic table); clusters and shrinkage tuned on an
              inner validation split (seed 14, 18%)
  basic       topic routing: the rival in every test, and the unfamiliar-question fallback
  modes       fitted on the inner validation split with routers trained on the rest (modes_fit.py); the fast-mode
              promise is fixed; calib.npz keeps those validation predictions for `llm-router bench`
  halluc      P(hallucination) and P(checkable), same family; penalty in balanced mode, warning at the top share
  gate        local-density novelty gate flagging a fixed share of familiar questions (threshold from the inner
              split); fallback topic + difficulty with the strongest model's quality counted heavy_weight times
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .arms import Pool
from .eval.experiment import RouterSpec, default_specs, tune_family
from .eval.ratios import default_tau
from .modes_fit import evaluate_modes, fit_modes
from .novelty import LocalDensity
from .policy import arm_mask, decide, predicted_latency
from .routers.base import QualityRouter, RouterData
from .routers.difficulty import TopicDifficulty
from .routers.hybrid import ClusterRouter
from .routers.tokens import TokenModel
from .splits import split_assign

EMBEDDER = {"name": "BAAI/bge-small-en-v1.5", "backend": "fastembed"}


def cluster_spec(ks=(32, 64, 128, 256), smoothings=(5.0, 20.0)) -> RouterSpec:
    return RouterSpec("cluster", False, [lambda k=k, s=s: ClusterRouter(n_clusters=k, smoothing=s)
                                         for k in ks for s in smoothings])


@dataclass(frozen=True)
class Recipe:
    fast_promise_s: float = 11.807807227769704      # product promise for fast mode (90% of answers within it)
    halluc_penalty: dict = field(default_factory=lambda: {"balanced": 1.0})
    warn_share: float = 0.10                        # warn on the riskiest 10% of answers
    gate: dict = field(default_factory=lambda: {"flag_familiar": 0.10, "heavy_arm": "qwen3-4b", "heavy_weight": 1.15,
                                                "fallback": "topic_difficulty", "k": 5})
    gate_modes: tuple = ("fast", "balanced", "accurate", "deep")
    inner_seed: int = 14
    val_share: float = 0.18
    # balanced: q - 0.08 log2(t / t_fastest) - 0.02 per reference second beyond 15 s (None: the knee in seconds)
    balanced: dict | None = field(default_factory=lambda: {"time_curve": "log_ratio", "per_doubling": 0.08,
                                                           "lam": 0.02, "beyond_s": 15.0})


def risk_model(router: QualityRouter) -> QualityRouter:
    """Same family as the router, predicting one probability per model (no length model of its own)."""
    m = router.clone()
    m.token_model = TokenModel("mean")
    return m


class ArtifactBuilder:
    """`halluc_labels`: the automatic hallucination label per (question, model), NaN where undefined (optional);
    `graders`: each question's grader, for the difficulty measure's success threshold (optional)."""

    def __init__(self, data: RouterData, pool: Pool, recipe: Recipe = Recipe(), halluc_labels: np.ndarray | None = None,
                 graders: list[str] | None = None, spec: RouterSpec | None = None):
        self.data, self.pool, self.recipe = data, pool, recipe
        self.H, self.graders = halluc_labels, graders
        self.spec = spec or cluster_spec()
        inner = split_assign(data.ids, data.use_case, seed=recipe.inner_seed, frac=(1 - recipe.val_share, recipe.val_share, 0.0))
        self.tr, self.va = data.subset(np.flatnonzero(inner == "train")), data.subset(np.flatnonzero(inner == "val"))
        self.basic_spec = next(s for s in default_specs(None, fast=True) if s.family == "topic_trained")

    def routers(self) -> tuple[QualityRouter, QualityRouter]:
        """The tuned (unfitted) router and topic-routing configurations."""
        ours = tune_family(self.spec, self.tr, self.va, self.pool)
        basic = tune_family(self.basic_spec, self.tr, self.va, self.pool)
        print(f"tuned: {ours.router.name} (val AUC {ours.val_auc:.4f}), {basic.router.name}", flush=True)
        return ours.router, basic.router

    def modes(self, ours: QualityRouter, basic: QualityRouter):
        ours_tr = ours.clone().fit(self.tr)
        modes, info = fit_modes(ours_tr, self.va, self.pool, fast_budget_s=self.recipe.fast_promise_s,
                                balanced=self.recipe.balanced)
        bmodes, _ = fit_modes(basic.clone().fit(self.tr), self.va, self.pool, fast_budget_s=self.recipe.fast_promise_s,
                              balanced=self.recipe.balanced)
        return modes, bmodes, info, ours_tr

    def calibration(self, ours_tr: QualityRouter, out: Path) -> None:
        pred = ours_tr.predict(self.va)
        np.savez_compressed(out / "calib.npz", arm_ids=np.array(self.va.arm_ids), q_hat=pred.q.astype(np.float32),
                            tok_hat=pred.tokens.astype(np.float32), prompt_tokens=self.va.prompt_tokens.astype(np.float32),
                            Q=self.va.Q.astype(np.float32), T=self.va.T.astype(np.float32))

    def hallucination(self, shipped: QualityRouter, modes: dict, out: Path) -> dict:
        d, H = self.data, self.H
        A = np.repeat(np.isfinite(H).any(1, keepdims=True).astype(float), len(d.arm_ids), 1)
        hr, ar = (risk_model(shipped).fit(replace(d, Q=Y, D=None)) for Y in (H, A))
        hr.save(out / "halluc.pkl")
        ar.save(out / "checkable.pkl")
        pred = shipped.predict(d)
        lat = predicted_latency(self.pool, d.arm_ids, d.prompt_tokens, pred.tokens)
        risk = np.clip(hr.predict(d).q, 0, 1) * np.clip(ar.predict(d).q, 0, 1)
        cfg, mu = modes["balanced"], self.recipe.halluc_penalty.get("balanced", 0.0)
        mask = arm_mask(cfg, d.arm_ids, [self.pool.arm(a).deep_capable for a in d.arm_ids])
        c = np.asarray(decide(cfg, replace(pred, q=pred.q - mu * risk), lat, mask), int)
        return {"halluc_penalty": dict(self.recipe.halluc_penalty),
                "halluc_warn": float(np.quantile(risk[np.arange(len(d)), c], 1 - self.recipe.warn_share)),
                "halluc_model": {"n_train": int(len(d)), "n_checkable": int(np.isfinite(H).any(1).sum()),
                                 "rate_by_model": {a: float(np.nanmean(H[:, k])) for k, a in enumerate(d.arm_ids)}}}

    def gate(self, basic_full: QualityRouter, out: Path) -> dict:
        g = self.recipe.gate
        threshold = LocalDensity(g["k"]).fit(self.tr.emb).threshold(self.va.emb, g["flag_familiar"])
        own = LocalDensity(g["k"]).fit(self.data.emb).own
        np.savez_compressed(out / "novelty.npz", emb=self.data.emb.astype(np.float16), own=own.astype(np.float32))
        graders = self.graders or ["exact_match"] * len(self.data)
        with open(out / "difficulty.pkl", "wb") as fh:
            pickle.dump(TopicDifficulty().fit(self.data, basic_full, default_tau(graders)), fh)
        return {"remote": {"detector": "local_knn5", "threshold": threshold, **g, "modes": list(self.recipe.gate_modes),
                           "n_reference": int(len(self.data))}}

    def build(self, out: str | Path, source: str = "") -> dict:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        ours, basic = self.routers()
        modes, bmodes, info, ours_tr = self.modes(ours, basic)
        self.calibration(ours_tr, out)
        shipped, basic_full = ours.clone().fit(self.data), basic.clone().fit(self.data)
        shipped.save(out / "router.pkl")
        basic_full.save(out / "basic.pkl")
        usage = evaluate_modes(ours_tr, self.va, self.pool, modes)
        meta = {"router_name": shipped.name, "router_family": self.spec.family, "basic_name": basic_full.name,
                "basic_family": "topic_trained", "arm_ids": list(self.data.arm_ids), "n_train": int(len(self.data)),
                "data_hash": hashlib.sha1("".join(sorted(map(str, self.data.ids))).encode()).hexdigest()[:12],
                "modes": {k: v.to_dict() for k, v in modes.items()}, "basic_modes": {k: v.to_dict() for k, v in bmodes.items()},
                "mode_fit": info, "embedder": EMBEDDER,
                "mode_usage_validation": {k: v["arm_mix"] for k, v in usage.items()}, "source": source}
        if self.H is not None:
            meta.update(self.hallucination(shipped, modes, out))
        meta.update(self.gate(basic_full, out))
        (out / "router.json").write_text(json.dumps(meta, indent=2))
        return meta
