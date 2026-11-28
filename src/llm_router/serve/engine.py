"""Runtime: load the shipped router artifact, route a question, generate with the chosen arm.

artifacts/router/
  router.pkl        selected learned router (quality + depth + token predictors)
  basic.pkl         strongest basic router (for --vs-basic)
  router.json       arm ids, mode configs, embedder, provenance (data hash, metrics)
artifacts/cpu_profile.json   measured on this machine by `llm-router bench`
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..arms import load_pool
from ..features import approx_tokens, get_embedder, hand_features
from ..io_utils import repo_path
from ..policy import DEFAULT_MODES, ModeConfig, arm_mask, decide, explain, predicted_latency
from ..routers.base import QualityRouter, RouterData

# Concise by default: the router's length (and so latency) predictions were learned on benchmark
# answers, which are compact; a generic "be helpful" prompt makes small models write long essays.
DEMO_SYSTEM = ("You are a helpful assistant for employees of a large company. Answer accurately and concisely: "
               "give the answer first, then only the explanation that is needed. For code, give the code with at most "
               "two sentences of explanation.")
DEEP_SYSTEM = ("You are a helpful assistant for employees of a large company. Think the problem through and give a "
               "thorough, well-structured answer.")


@dataclass
class RoutedQuestion:
    text: str
    mode: str
    arm: str
    explanation: object
    route_ms: float
    basic_arm: str | None = None


class RouterEngine:
    def __init__(self, artifact_dir: str | Path | None = None, backend: str = "auto", models_dir: str | Path | None = None,
                 server_urls: dict[str, str] | None = None, n_threads: int | None = None,
                 max_resident: int = 0, n_ctx: int = 4096):
        self.dir = Path(artifact_dir or repo_path("artifacts", "router"))
        meta = json.loads((self.dir / "router.json").read_text())
        self.meta = meta
        self.arm_ids: list[str] = meta["arm_ids"]
        self.pool = load_pool(arm_ids=self.arm_ids)
        self.router = QualityRouter.load(self.dir / "router.pkl")
        self.basic = QualityRouter.load(self.dir / "basic.pkl") if (self.dir / "basic.pkl").exists() else None
        self.modes = {k: ModeConfig(**v) for k, v in meta.get("modes", {}).items()} or dict(DEFAULT_MODES)
        emb = meta.get("embedder", self.pool.embedder)
        self.embedder = get_embedder(emb["name"], emb["backend"])
        self.deep_capable = [self.pool.arm(a).deep_capable for a in self.arm_ids]
        self.backend_kind, self.models_dir = backend, Path(models_dir or repo_path("models"))
        self.server_urls, self.n_threads = server_urls or {}, n_threads
        from collections import OrderedDict

        self._loaded: "OrderedDict[str, object]" = OrderedDict()
        self.max_resident, self.n_ctx = max_resident, n_ctx
        self.full_pool = load_pool()  # includes thinking variants used by `deep` mode

    # ------------------------------------------------------------------ routing
    def _features(self, text: str) -> RouterData:
        emb = self.embedder.encode([text])
        pt = approx_tokens(DEMO_SYSTEM + text) + 12
        return RouterData(ids=np.array(["q"]), texts=[text], use_case=np.array(["?"]), source=np.array(["?"]),
                          emb=emb, hand=hand_features([text]), prompt_tokens=np.array([pt], dtype=float),
                          arm_ids=self.arm_ids)

    def route(self, text: str, mode: str = "balanced", with_basic: bool = False) -> RoutedQuestion:
        t0 = time.perf_counter()
        x = self._features(text)
        cfg = self.modes[mode]
        pred = self.router.predict(x)
        lat = predicted_latency(self.pool, self.arm_ids, x.prompt_tokens, pred.tokens)
        mask = arm_mask(cfg, self.arm_ids, self.deep_capable)
        choice = int(decide(cfg, pred, lat, mask)[0])
        route_ms = (time.perf_counter() - t0) * 1000
        exp = explain(cfg, self.arm_ids, pred, lat, choice, mask)
        basic_arm = None
        if with_basic and self.basic is not None:
            bp = self.basic.predict(x)
            blat = predicted_latency(self.pool, self.arm_ids, x.prompt_tokens, bp.tokens)
            basic_arm = self.arm_ids[int(decide(cfg, bp, blat, mask)[0])]
        return RoutedQuestion(text, mode, self.arm_ids[choice], exp, route_ms, basic_arm)

    # ------------------------------------------------------------------ generation
    def _backend_for(self, arm_id: str):
        model_id = self.full_pool.arm(arm_id).model
        if model_id in self._loaded:
            self._loaded.move_to_end(model_id)
            return self._loaded[model_id]
        # Low-RAM laptops: keep only the most recently used models in memory.
        while self.max_resident and len(self._loaded) >= self.max_resident:
            _, old = self._loaded.popitem(last=False)
            del old
        kind = self.backend_kind
        if kind == "auto":
            kind = "server" if model_id in self.server_urls else "llama_cpp"
        if kind == "server":
            from ..backends import ServerBackend

            be = ServerBackend(self.server_urls[model_id])
        else:
            from ..backends import LlamaCppBackend

            be = LlamaCppBackend(str(self.models_dir / f"{model_id}.gguf"), n_ctx=self.n_ctx, n_threads=self.n_threads)
        self._loaded[model_id] = be
        return be

    def warm_up(self) -> None:
        for a in self.arm_ids[: self.max_resident or None]:
            self._backend_for(a)

    def answer_arm(self, arm_id: str, mode: str) -> str:
        """`deep` mode upgrades the chosen model to its thinking variant when one is configured."""
        if mode == "deep":
            base = self.full_pool.arm(arm_id)
            for a in self.full_pool.arms:
                if a.model == base.model and a.thinking and a.deep_capable:
                    return a.id
        return arm_id

    def stream_answer(self, arm_id: str, text: str, mode: str = "balanced"):
        arm_id = self.answer_arm(arm_id, mode)
        arm = self.full_pool.arm(arm_id)
        system = DEEP_SYSTEM if mode == "deep" else DEMO_SYSTEM
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": text}]
        max_tokens = arm.max_tokens if mode != "fast" else min(arm.max_tokens, 384)
        yield from self._backend_for(arm_id).stream(msgs, max_tokens=max_tokens, temperature=0.0, thinking=arm.thinking)
