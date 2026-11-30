"""Routing at runtime: load the shipped artifact and decide which model answers a question, and why.

artifacts/router/
  router.pkl, basic.pkl        the shipped router, and topic routing (the basic router, also the unfamiliar fallback)
  router.json                  arm ids, mode settings, embedder, gate settings, provenance
  halluc.pkl, checkable.pkl    hallucination risk per model
  novelty.npz, difficulty.pkl  unfamiliar-question gate and its fallback's difficulty measure
  calib.npz                    calibration set for `llm-router bench` (serve/timing.py)
Built by scripts/build_artifact.py. The routing logic itself is llm_router.system.RoutingSystem.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..arms import load_pool
from ..features import approx_tokens, get_embedder, hand_features
from ..io_utils import repo_path
from ..policy import ModeConfig, RouteExplanation, arm_mask, decide, explain, utility, within_gap
from ..routers.base import RouterData
from ..system import RoutingSystem
from .runner import SYSTEM, ModelRunner
from .timing import Timing


@dataclass
class RoutedQuestion:
    text: str
    mode: str
    arm: str
    explanation: RouteExplanation
    route_ms: float
    basic_arm: str | None = None
    ranking: list[str] = field(default_factory=list)   # allowed models, best first (a failed answer check retries the next)
    notes: list[str] = field(default_factory=list)     # short lines shown under the decision
    requested: str = ""                                 # the mode asked for (differs from `mode` for high-stakes requests)


class RouterEngine:
    def __init__(self, artifact_dir: str | Path | None = None, backend: str = "auto", models_dir: str | Path | None = None,
                 server_urls: dict[str, str] | None = None, n_threads: int | None = None,
                 max_resident: int = 0, n_ctx: int = 4096, timing: str = "relative"):
        self.dir = Path(artifact_dir or repo_path("artifacts", "router"))
        self.meta = json.loads((self.dir / "router.json").read_text())
        self.arm_ids: list[str] = self.meta["arm_ids"]
        shipped_modes = {k: ModeConfig(**v) for k, v in self.meta["modes"].items()}
        self.timing = Timing.load(self.dir, self.arm_ids, shipped_modes, timing)
        self.pool, self.modes = self.timing.pool, self.timing.modes
        self.system = RoutingSystem.load(self.dir, self.pool)
        emb = self.meta.get("embedder", self.pool.embedder)
        self.embedder = get_embedder(emb["name"], emb["backend"])
        self.deep_capable = [self.pool.arm(a).deep_capable for a in self.arm_ids]
        full_pool = load_pool(arm_ids=list(dict.fromkeys(load_pool().arm_ids + self.arm_ids)))  # + thinking variants
        self.runner = ModelRunner(full_pool, backend, models_dir, server_urls, n_threads, max_resident, n_ctx)

    @property
    def mode_names(self) -> list[str]:
        return list(self.modes)

    def features(self, text: str) -> RouterData:
        return RouterData(ids=np.array(["q"]), texts=[text], use_case=np.array(["?"]), source=np.array(["?"]),
                          emb=self.embedder.encode([text]), hand=hand_features([text]),
                          prompt_tokens=np.array([approx_tokens(SYSTEM + text) + 12], dtype=float), arm_ids=self.arm_ids)

    def route(self, text: str, mode: str = "balanced", with_basic: bool = False) -> RoutedQuestion:
        t0 = time.perf_counter()
        x, system, notes = self.features(text), self.system, []
        requested = mode
        if system.stakes is not None:
            p_high = float(system.stakes.probability(x)[0])
            mode = system.stakes.decision_mode(p_high, requested)
            if mode != requested:
                notes.append(f"[warn]high-consequence request (P = {p_high:.0%}): answered as in {mode} mode, "
                             f"whatever mode was asked for; have a person check it before acting on it")
        cfg = self.modes[mode]
        mask = arm_mask(cfg, self.arm_ids, self.deep_capable)
        s = system.score(x, mode)
        decision = replace(s.pred, q=s.q)
        forced = s.forced is not None and s.forced[0] >= 0
        choice = int(s.forced[0]) if forced else int(decide(cfg, decision, s.latency, mask)[0])
        guard_note = None
        if cfg.max_gap is not None and not forced:
            free = int(decide(replace(cfg, max_gap=None), decision, s.latency, mask)[0])
            if free != choice:
                best = int(np.argmax(np.where(np.asarray(mask, bool), s.q[0], -np.inf)))
                guard_note = (f"quality guard: {self.arm_ids[free]} (predicted {s.q[0, free]:.2f}) is more than "
                              f"{cfg.max_gap:.2f} below the best ({self.arm_ids[best]}, {s.q[0, best]:.2f}), so not considered")
        small_talk = False
        if system.no_task is not None and mode == requested and system.no_task.arm in self.arm_ids:
            p_none = float(system.no_task.probability(x)[0])
            if system.no_task.flags(p_none, mode):
                small_talk = True
                choice = self.arm_ids.index(system.no_task.arm)
                notes.append(f"no task detected (P = {p_none:.0%}); judged on 491 such messages, Qwen3-0.6B replies as "
                             f"well as Qwen3-4B, 4.5 s sooner")
        very_simple = False
        if system.simple is not None and not small_talk and mode == requested:
            p_simple = float(system.simple.probability(x)[0])
            if system.simple.flags(p_simple, mode):
                use_case, arm = system.simple.choose(x)
                k = self.arm_ids.index(arm) if arm in self.arm_ids else -1
                # only ever a cheaper answer: the policy's model must be allowed and predicted no slower than the choice
                if k >= 0 and mask[k] and s.latency[0, k] <= s.latency[0, choice] + 1e-9:
                    gap = cfg.max_gap if cfg.max_gap is not None else system.simple.max_gap
                    if gap is None or within_gap(replace(cfg, max_gap=gap), s.q, mask)[0, k]:
                        very_simple = True
                        choice = self.arm_ids.index(arm)
                        notes.append(system.simple.note(p_simple, use_case, arm))
                    elif k != choice:
                        notes.append(f"very simple request (P = {p_simple:.0%}), but {arm}'s predicted quality is more than "
                                     f"{gap:.2f} below the best: {mode}'s own choice stands")
        if guard_note and not small_talk and not very_simple:
            notes.append(guard_note)
        rule = system.short_rule
        rule_hit = None
        if (rule is not None and not small_talk and not very_simple and mode == requested and mode in rule.applies_to
                and rule.arm in self.arm_ids):
            rule_hit = rule.matches(text, float(approx_tokens(text)))
            if rule_hit:
                choice = self.arm_ids.index(rule.arm)
                notes.append(f"short prompt, {rule_hit}: sent to {rule.arm}")
        u = np.where(np.asarray(mask, bool), utility(cfg, decision, s.latency)[0] - 1e-9 * s.latency[0], -np.inf)
        ranking = [self.arm_ids[choice]] + [self.arm_ids[k] for k in np.argsort(-u) if np.isfinite(u[k]) and k != choice]

        shown = replace(s.pred, q=s.q) if s.difficulty10 is not None else s.pred
        exp = explain(cfg, self.arm_ids, shown, s.latency, choice, mask, time_scale=self.timing.scale,
                      time_offset=self.timing.offset_row(self.arm_ids))
        if small_talk:
            exp.reason = "a message with no task in it: the fastest model replies as well as the largest"
        elif very_simple:
            exp.reason = "a very simple request: the cheapest model that answers such requests about as well as the best"
        elif rule_hit:
            exp.reason = "short-prompt rule"
        if s.difficulty10 is not None:
            exp.extras["difficulty"] = float(s.difficulty10[0])
            notes.append(f"difficulty {s.difficulty10[0]:.1f}/10 (0 = the easiest questions seen, 10 = the hardest)")
        if s.similarity is not None:
            exp.extras.update(similarity_to_labelled=float(s.similarity[0]), remoteness=float(s.remoteness[0]))
        if s.unfamiliar[0] and not small_talk and not very_simple:
            exp.extras["remote"] = True
            notes.append(f"unfamiliar kind of question (remoteness {s.remoteness[0]:.2f} > {system.gate.threshold:.2f}): "
                         f"{system.gate.describe()}; logged for labelling")
        if s.risk is not None:
            exp.extras["halluc_risk"] = {a: float(s.risk[0, i]) for i, a in enumerate(self.arm_ids)}
            if system.halluc.weight(mode) > 0 and not s.unfamiliar[0]:
                notes.append("hallucination risk counted against each model's predicted quality")
            if system.halluc.warn is not None and s.risk[0, choice] >= system.halluc.warn:
                exp.extras["halluc_warning"] = float(s.risk[0, choice])
                notes.append(f"[warn]high hallucination risk ({s.risk[0, choice]:.0%}): verify the answer against a source")
        basic_arm = None
        if with_basic and system.basic is not None:
            bp = system.basic.predict(x)
            basic_arm = self.arm_ids[int(decide(cfg, bp, system.latency(x, bp.tokens), mask)[0])]
        return RoutedQuestion(text, mode, self.arm_ids[choice], exp, (time.perf_counter() - t0) * 1000, basic_arm,
                              ranking, notes, requested)

