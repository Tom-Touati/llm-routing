"""The shipped routing system as one vectorised object: the router's predictions, the hallucination penalty and the
unfamiliar-question gate, turned into the quality and latency a mode decides on.

The demo (serve/engine.py) routes one question at a time with it; the evaluation and the ablations score thousands
with the same code, so what is measured is what ships.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .arms import Pool
from .novelty import LocalDensity
from .policy import predicted_latency
from .routers.base import Prediction, QualityRouter, RouterData


class HallucinationRisk:
    """P(hallucination) x P(the answer can be checked), per model; subtracted (x weight) from predicted quality in the
    modes listed in `penalty`."""

    def __init__(self, halluc: QualityRouter, checkable: QualityRouter, penalty: dict[str, float], warn: float | None):
        self.halluc, self.checkable, self.penalty, self.warn = halluc, checkable, penalty, warn

    @classmethod
    def load(cls, art: Path, meta: dict) -> "HallucinationRisk | None":
        if not ((art / "halluc.pkl").exists() and (art / "checkable.pkl").exists()):
            return None
        return cls(QualityRouter.load(art / "halluc.pkl"), QualityRouter.load(art / "checkable.pkl"),
                   meta.get("halluc_penalty", {}), meta.get("halluc_warn"))

    def risk(self, x: RouterData) -> np.ndarray:
        return np.clip(self.halluc.predict(x).q, 0, 1) * np.clip(self.checkable.predict(x).q, 0, 1)

    def weight(self, mode: str) -> float:
        return float(self.penalty.get(mode, 0.0))


class NoveltyGate:
    """Unfamiliar questions: far from their k closest labelled questions, relative to how tightly those sit together
    (local density ratio). Flagged questions are routed by topic and a difficulty measure, with the strongest model's
    predicted quality counted `heavy_weight` times; fallback "heavy" sends them to that model instead."""

    def __init__(self, emb: np.ndarray, own: np.ndarray, cfg: dict, difficulty=None):
        self.cfg, self.difficulty = cfg, difficulty
        self.k, self.threshold = int(cfg.get("k", 5)), float(cfg["threshold"])
        self.density = LocalDensity.from_arrays(emb, own, self.k)
        self.fallback, self.heavy_arm = cfg.get("fallback", "topic_difficulty"), cfg.get("heavy_arm")
        self.heavy_weight, self.modes = float(cfg.get("heavy_weight", 1.0)), list(cfg.get("modes", []))

    @classmethod
    def load(cls, art: Path, meta: dict) -> "NoveltyGate | None":
        cfg = meta.get("remote")
        if not cfg or not (art / "novelty.npz").exists():
            return None
        z = np.load(art / "novelty.npz")
        difficulty = None
        if (art / "difficulty.pkl").exists():
            with open(art / "difficulty.pkl", "rb") as fh:
                difficulty = pickle.load(fh)
        return cls(z["emb"].astype(np.float32), z["own"].astype(np.float32), cfg, difficulty)

    def score(self, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mean similarity to the k nearest labelled questions, remoteness), one per row of `emb`."""
        return self.density.scores(emb.astype(np.float32))

    def fallback_prediction(self, x: RouterData, basic: QualityRouter, arm_ids: list[str]) -> Prediction:
        pred = basic.predict(x)
        if self.fallback == "topic_difficulty" and self.difficulty is not None:
            pred = replace(pred, q=self.difficulty.adjust(x, pred.q))
        if self.heavy_weight != 1.0 and self.heavy_arm in arm_ids:
            q = pred.q.copy()
            q[:, arm_ids.index(self.heavy_arm)] *= self.heavy_weight
            pred = replace(pred, q=q)
        return pred

    def describe(self) -> str:
        if self.fallback == "heavy":
            return f"sent to {self.heavy_arm}"
        how = "topic and difficulty" if self.fallback == "topic_difficulty" else "topic"
        extra = f", {self.heavy_arm} counted x{self.heavy_weight:g}" if self.heavy_weight != 1.0 else ""
        return f"routed by {how} instead of by similar questions{extra}"


class StakesGate:
    """High-consequence requests (emergencies, safety, legal exposure, decisions that change the company's future):
    a judge-trained detector; flagged requests are answered in `mode` (the most accurate choice) whatever mode was
    asked for, and carry a warning. Built by scripts/consequence.py; evidence reports/consequence/results.md."""

    def __init__(self, detector, cfg: dict):
        self.detector, self.cfg = detector, cfg
        self.mode = cfg.get("mode", "accurate")
        self.applies_to = set(cfg.get("applies_to", ["fast", "balanced"]))

    @classmethod
    def load(cls, art: Path) -> "StakesGate | None":
        if not ((art / "consequence.pkl").exists() and (art / "consequence.json").exists()):
            return None
        from .routers.consequence import ConsequenceDetector

        cfg = json.loads((art / "consequence.json").read_text()).get("policy", {})
        return cls(ConsequenceDetector.load(art / "consequence.pkl"), cfg)

    def probability(self, x: RouterData) -> np.ndarray:
        return self.detector.score(x.emb, list(x.texts))

    def decision_mode(self, p: float, mode: str) -> str:
        return self.mode if p >= self.detector.threshold and mode in self.applies_to else mode


class ShortPromptRule:
    """A plain rule: a prompt of at most `max_words` words or `max_tokens` tokens goes to a cheap model (default
    qwen3-0.6b) in the listed modes. Set in router.json "rules"; thresholds and evidence: scripts/short_prompt_rule.py."""

    def __init__(self, cfg: dict):
        self.max_words, self.max_tokens = cfg.get("max_words"), cfg.get("max_tokens")
        self.arm = cfg.get("arm", "qwen3-0.6b")
        self.applies_to = set(cfg.get("applies_to", ["fast", "balanced"]))

    @classmethod
    def load(cls, meta: dict) -> "ShortPromptRule | None":
        cfg = (meta.get("rules") or {}).get("short_prompt")
        return cls(cfg) if cfg and cfg.get("enabled", True) else None

    def matches(self, text: str, prompt_tokens: float | None = None) -> str | None:
        words = len(text.split())
        if self.max_words is not None and words <= self.max_words:
            return f"{words} word{'s' if words != 1 else ''} (rule: at most {self.max_words})"
        if self.max_tokens is not None and prompt_tokens is not None and prompt_tokens <= self.max_tokens:
            return f"about {prompt_tokens:.0f} tokens (rule: at most {self.max_tokens})"
        return None


class NoTaskGate:
    """Messages that ask for nothing (greetings, thanks, small talk, "i love toast"): every model replies about equally
    well, so the fastest one answers, whatever the mode except deep. Built by scripts/no_task.py; evidence
    reports/no_task/results.md."""

    def __init__(self, detector, cfg: dict):
        self.detector, self.arm = detector, cfg.get("arm", "qwen3-0.6b")
        self.applies_to = set(cfg.get("applies_to", ["fast", "economy", "balanced", "accurate"]))

    @classmethod
    def load(cls, art: Path) -> "NoTaskGate | None":
        if not ((art / "no_task.pkl").exists() and (art / "no_task.json").exists()):
            return None
        from .routers.no_task import NoTaskDetector

        return cls(NoTaskDetector.load(art / "no_task.pkl"), json.loads((art / "no_task.json").read_text()).get("policy", {}))

    def probability(self, x: RouterData) -> np.ndarray:
        return self.detector.score(x.emb, list(x.texts))

    def flags(self, p: float, mode: str) -> bool:
        return p >= self.detector.threshold and mode in self.applies_to


class SimpleRequestGate:
    """Very simple requests ("create a list of 1-5 in python", "reverse a string", "what is 12*7?"): a judge-trained
    detector; a flagged request goes to the cheapest model whose judged quality on very simple requests of its use case
    is within `close` of the best model's (use case = nearest centroid of the development requests), in the modes listed
    (fast and balanced only, whatever the json lists). Built by scripts/simple_round.py; evidence
    reports/simple_requests/results.md."""

    MODES = {"fast", "balanced"}

    def __init__(self, detector, policy, cfg: dict):
        self.detector, self.policy = detector, policy
        self.applies_to = set(policy.applies_to) & self.MODES
        self.n = int(cfg.get("n_simple", 0))
        self.close = float(cfg.get("close", 0.05))
        self.reference = cfg.get("reference_arm", "qwen3-4b")
        self.evidence = cfg.get("evidence_by_use_case", {})
        # optional quality guard on the override (simple.json "max_gap"; None = off): its model must be predicted within
        # max_gap of the best allowed model; the mode's own max_gap, when set, takes precedence
        self.max_gap = None if cfg.get("max_gap") is None else float(cfg["max_gap"])

    @classmethod
    def load(cls, art: Path) -> "SimpleRequestGate | None":
        if not ((art / "simple.pkl").exists() and (art / "simple.json").exists()):
            return None
        from .routers.simple import SimpleRequestDetector, SimpleRequestPolicy

        cfg = json.loads((art / "simple.json").read_text())
        if not cfg.get("wired", True):
            return None
        pol = cfg.get("policy", {})
        det = SimpleRequestDetector.load(art / "simple.pkl")
        if cfg.get("deployed_threshold") is not None:      # a stricter threshold than the trained one (simple.json)
            det.threshold = float(cfg["deployed_threshold"])
        return cls(det, SimpleRequestPolicy(pol), pol)

    def probability(self, x: RouterData) -> np.ndarray:
        return self.detector.score(x.emb, list(x.texts))

    def flags(self, p: float, mode: str) -> bool:
        return p >= self.detector.threshold and mode in self.applies_to

    def choose(self, x: RouterData) -> tuple[str | None, str]:
        """(use case, model) for the first row of x."""
        return self.policy.use_case(x.emb)[0], self.policy.arm(x.emb)[0]

    def note(self, p: float, use_case: str | None, arm: str) -> str:
        head = f"very simple request (P = {p:.0%})"
        ev = self.evidence.get(use_case or "", {})
        q, s, ref = ev.get("quality", {}), ev.get("seconds", {}), self.reference
        uc = (use_case or "").replace("_", " ")
        if arm in q and ref in q and arm != ref:
            return (f"{head}, {uc}: judged on {self.n} very simple requests, {arm} scores {q[arm]:.2f} on such requests "
                    f"vs {q[ref]:.2f} for {ref}, {s[ref] - s[arm]:.1f} s sooner")
        if arm in q:
            return (f"{head}, {uc}: judged on {self.n} very simple requests, {arm} scores {q[arm]:.2f} on such requests, "
                    f"the cheapest within {self.close:g} of the best")
        return f"{head}: judged on {self.n} very simple requests, sent to {arm}"


@dataclass
class Scored:
    """What a mode decides on, per question (rows) and model (columns)."""
    pred: Prediction            # the router's own prediction (shown in the demo)
    q: np.ndarray               # quality used for the decision (penalty and gate applied)
    latency: np.ndarray         # predicted seconds used for the decision
    risk: np.ndarray | None     # hallucination risk
    unfamiliar: np.ndarray      # bool per question
    similarity: np.ndarray | None
    remoteness: np.ndarray | None
    forced: np.ndarray | None = None   # model index forced by the "heavy" fallback, -1 elsewhere
    difficulty10: np.ndarray | None = None   # the difficulty head's 0-10 score (economy mode)


@dataclass
class RoutingSystem:
    router: QualityRouter
    pool: Pool
    basic: QualityRouter | None = None
    halluc: HallucinationRisk | None = None
    gate: NoveltyGate | None = None
    stakes: StakesGate | None = None
    difficulty_head: object | None = None     # routers.irt.DifficultyHead: P(right) per model for economy mode
    no_task: NoTaskGate | None = None
    short_rule: ShortPromptRule | None = None
    simple: SimpleRequestGate | None = None

    @classmethod
    def load(cls, art: str | Path, pool: Pool) -> "RoutingSystem":
        art = Path(art)
        meta = json.loads((art / "router.json").read_text())
        basic = QualityRouter.load(art / "basic.pkl") if (art / "basic.pkl").exists() else None
        head = None
        if (art / "difficulty_head.pkl").exists():
            with open(art / "difficulty_head.pkl", "rb") as fh:
                head = pickle.load(fh)
        return cls(QualityRouter.load(art / "router.pkl"), pool, basic, HallucinationRisk.load(art, meta),
                   NoveltyGate.load(art, meta), StakesGate.load(art), head, NoTaskGate.load(art),
                   ShortPromptRule.load(meta), SimpleRequestGate.load(art))

    def latency(self, x: RouterData, tokens: np.ndarray) -> np.ndarray:
        return predicted_latency(self.pool, x.arm_ids, x.prompt_tokens, tokens)

    def score(self, x: RouterData, mode: str) -> Scored:
        arms = list(x.arm_ids)
        pred = self.router.predict(x)
        q, tokens = pred.q, pred.tokens
        if mode == "economy" and self.difficulty_head is not None:      # chance of being right from the difficulty head
            return Scored(pred, self.difficulty_head.proba(x), self.latency(x, tokens), None, np.zeros(len(x), bool),
                          None, None, None, self.difficulty_head.score10(x))
        risk = self.halluc.risk(x) if self.halluc else None
        if risk is not None and self.halluc.weight(mode) > 0:
            q = q - self.halluc.weight(mode) * risk
        n = len(x)
        unfamiliar, sim, remote, forced = np.zeros(n, bool), None, None, None
        if self.gate is not None:
            sim, remote = self.gate.score(x.emb)
            unfamiliar = (remote > self.gate.threshold) & (mode in self.gate.modes)
        if unfamiliar.any() and self.gate.fallback != "heavy" and self.basic is not None:
            fb = self.gate.fallback_prediction(x, self.basic, arms)
            q, tokens = np.where(unfamiliar[:, None], fb.q, q), np.where(unfamiliar[:, None], fb.tokens, tokens)
        elif unfamiliar.any() and self.gate.heavy_arm in arms:
            forced = np.where(unfamiliar, arms.index(self.gate.heavy_arm), -1)
        return Scored(pred, q, self.latency(x, tokens), risk, unfamiliar, sim, remote, forced)
