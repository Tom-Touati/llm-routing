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
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..arms import load_pool
from ..features import approx_tokens, get_embedder, hand_features
from ..io_utils import repo_path
from ..modes_density import DensityMode, decide_density
from ..policy import DEFAULT_MODES, ModeConfig, RouteExplanation, arm_mask, decide, explain, predicted_latency, utility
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
    shots: list | None = None        # retrieved solved examples (few-shot), if any
    top3: list | None = None         # best-of-3 mode: the three arms that will answer
    ranking: list | None = None      # allowed arms, best first under this mode (a failed answer check retries the next)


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
        self.full_pool = load_pool(arm_ids=list(dict.fromkeys(load_pool().arm_ids + self.arm_ids)))  # + thinking variants (deep)
        # Density-aware modes (answer-space router): economic / balanced / performance, plus best-of-3.
        self.dmodes = {k: DensityMode(**v) for k, v in meta.get("density_modes", {}).items()}
        self.fewshot = meta.get("fewshot")            # {"theta": .., "modes": [..]} or None
        self.examples = None
        if self.fewshot and (self.dir / "examples.npz").exists():
            from .examples import ExampleStore

            self.examples = ExampleStore.load(self.dir)
        self.judge_arm = meta.get("best3_judge", "qwen3-4b")
        # Hallucination risk per arm (scripts/package_halluc.py): P(hallucination) x P(the question is checkable).
        # Shown for every mode; subtracted from predicted quality (x weight) in the modes listed in halluc_penalty.
        self.halluc = self.checkable = None
        if (self.dir / "halluc.pkl").exists() and (self.dir / "checkable.pkl").exists():
            self.halluc = QualityRouter.load(self.dir / "halluc.pkl")
            self.checkable = QualityRouter.load(self.dir / "checkable.pkl")
        self.halluc_penalty = meta.get("halluc_penalty", {})
        # Remote questions (scripts/package_remote.py): far from every labelled training question -> heavy model.
        self.remote = meta.get("remote")
        self.difficulty = None
        if (self.dir / "difficulty.pkl").exists():
            import pickle

            with open(self.dir / "difficulty.pkl", "rb") as fh:
                self.difficulty = pickle.load(fh)
        self.novelty_emb = None
        if self.remote and (self.dir / "novelty.npz").exists():
            nz = np.load(self.dir / "novelty.npz")
            self.novelty_emb, self.novelty_own = nz["emb"].astype(np.float32), nz["own"].astype(np.float32)
        self.params_b = [self.full_pool.models[self.full_pool.arm(a).model].params_b for a in self.arm_ids]

    @property
    def mode_names(self) -> list[str]:
        if self.dmodes and hasattr(self.router, "components"):
            return list(self.dmodes) + ["best3", "deep"]
        return list(self.modes)

    # ------------------------------------------------------------------ routing
    def _features(self, text: str) -> RouterData:
        emb = self.embedder.encode([text])
        pt = approx_tokens(DEMO_SYSTEM + text) + 12
        return RouterData(ids=np.array(["q"]), texts=[text], use_case=np.array(["?"]), source=np.array(["?"]),
                          emb=emb, hand=hand_features([text]), prompt_tokens=np.array([pt], dtype=float),
                          arm_ids=self.arm_ids)

    def _route_density(self, text: str, mode: str, x: RouterData, t0: float) -> RoutedQuestion:
        c = self.router.components(x)
        tok = self.router.predict(x).tokens
        lat = predicted_latency(self.pool, self.arm_ids, x.prompt_tokens, tok)
        md = self.dmodes.get(mode) or self.dmodes["performance"]
        q, sig, mass = c["q"], c["sigma"], c["mass"]
        choice = int(decide_density(md, q, sig, mass, lat, self.params_b)[0])
        top3 = None
        if mode == "best3":
            top3 = [self.arm_ids[k] for k in np.argsort(-q[0])[:3]]
            choice = self.arm_ids.index(top3[0])
        sparse = bool(mass[0] < md.tau)
        arm = self.arm_ids[choice]
        if mode == "best3":
            reason = f"best-of-3: {', '.join(top3)} answer, the local judge ({self.judge_arm}) picks one"
        elif sparse:
            reason = (f"few similar past questions (density {mass[0]:.2f} < {md.tau:.2f}): only models >= "
                      f"{md.min_params_sparse:g}B allowed; best of those under '{mode}'")
        else:
            reason = f"best predicted quality minus uncertainty and latency under '{mode}' (density {mass[0]:.2f})"
        exp = RouteExplanation(mode, arm, {a: float(q[0, i]) for i, a in enumerate(self.arm_ids)},
                               {a: float(lat[0, i]) for i, a in enumerate(self.arm_ids)}, None, reason,
                               extras={"sigma": {a: float(sig[0, i]) for i, a in enumerate(self.arm_ids)},
                                       "density": float(mass[0]), "sparse": sparse})
        shots = None
        if self.examples is not None and mode in self.fewshot.get("modes", []):
            shots = self.examples.retrieve(x.emb[0], float(self.fewshot["theta"])) or None
        return RoutedQuestion(text, mode, arm, exp, (time.perf_counter() - t0) * 1000, None, shots, top3)

    def route(self, text: str, mode: str = "balanced", with_basic: bool = False) -> RoutedQuestion:
        t0 = time.perf_counter()
        x = self._features(text)
        if hasattr(self.router, "components") and (mode in self.dmodes or (mode == "best3" and self.dmodes)):
            return self._route_density(text, mode, x, t0)
        cfg = self.modes[mode]
        pred = self.router.predict(x)
        lat = predicted_latency(self.pool, self.arm_ids, x.prompt_tokens, pred.tokens)
        mask = arm_mask(cfg, self.arm_ids, self.deep_capable)
        risk = None
        if self.halluc is not None:
            risk = np.clip(self.halluc.predict(x).q, 0, 1) * np.clip(self.checkable.predict(x).q, 0, 1)
        mu = float(self.halluc_penalty.get(mode, 0.0))
        pred_d = replace(pred, q=pred.q - mu * risk) if (risk is not None and mu > 0) else pred
        choice = int(decide(cfg, pred_d, lat, mask)[0])
        remote_sim = remote_score = None
        if self.novelty_emb is not None:
            sims = self.novelty_emb @ x.emb[0].astype(np.float32)
            k = int(self.remote.get("k", 5))
            top = np.argsort(sims)[-k:]
            remote_sim = float(sims[top].mean())
            # local_knn5: distance to the k closest labelled questions, relative to their own neighbour distance
            remote_score = (1 - remote_sim) / max(1e-6, 1 - float(self.novelty_own[top].mean()))
        fallback = (self.remote or {}).get("fallback", "heavy")      # "heavy" model or "topic" routing
        is_remote = (remote_score is not None and remote_score > float(self.remote["threshold"])
                     and mode in self.remote.get("modes", []))
        if is_remote and fallback in ("topic", "topic_difficulty") and self.basic is not None:
            # unfamiliar question: trust the coarse topic table (shifted by a general difficulty measure), not
            # clusters that never saw this kind of request
            pred_d = self.basic.predict(x)
            if fallback == "topic_difficulty" and self.difficulty is not None:
                pred_d = replace(pred_d, q=self.difficulty.adjust(x, pred_d.q))
            hw = float(self.remote.get("heavy_weight", 1.0))
            if hw != 1.0 and self.remote.get("heavy_arm") in self.arm_ids:
                q = pred_d.q.copy()
                q[:, self.arm_ids.index(self.remote["heavy_arm"])] *= hw   # the heavy model counts hw times
                pred_d = replace(pred_d, q=q)
            lat = predicted_latency(self.pool, self.arm_ids, x.prompt_tokens, pred_d.tokens)
            choice = int(decide(cfg, pred_d, lat, mask)[0])
        elif is_remote and self.remote.get("heavy_arm") in self.arm_ids:
            choice = self.arm_ids.index(self.remote["heavy_arm"])
        else:
            is_remote = False
        u = np.where(np.asarray(mask, bool), utility(cfg, pred_d, lat)[0] - 1e-9 * lat[0], -np.inf)
        ranking = [self.arm_ids[k] for k in np.argsort(-u) if np.isfinite(u[k])]
        route_ms = (time.perf_counter() - t0) * 1000
        exp = explain(cfg, self.arm_ids, pred, lat, choice, mask)
        if remote_sim is not None:
            exp.extras["similarity_to_labelled"] = remote_sim
            exp.extras["remoteness"] = remote_score
        if is_remote:
            exp.extras["remote"] = True
            hw = float(self.remote.get("heavy_weight", 1.0))
            extra = f", strongest model counted x{hw:g}" if hw != 1.0 else ""
            how = {"topic": f"routed by topic instead of by similar questions{extra}",
                   "topic_difficulty": f"routed by topic and difficulty instead of by similar questions{extra}"}.get(
                       fallback, "sent to the heavier model")
            exp.reason = (f"new kind of question (far from every labelled question: remoteness {remote_score:.2f} > "
                          f"{float(self.remote['threshold']):.2f}): {how}, {self.arm_ids[choice]}")
            ranking = [self.arm_ids[choice]] + [a for a in ranking if a != self.arm_ids[choice]]
        if risk is not None:
            exp.extras["halluc_risk"] = {a: float(risk[0, i]) for i, a in enumerate(self.arm_ids)}
            warn = self.meta.get("halluc_warn")
            if warn is not None and risk[0, choice] >= warn:
                exp.extras["halluc_warning"] = float(risk[0, choice])
            if mu > 0:
                exp.reason += " (hallucination risk counted)"
        basic_arm = None
        if with_basic and self.basic is not None:
            bp = self.basic.predict(x)
            blat = predicted_latency(self.pool, self.arm_ids, x.prompt_tokens, bp.tokens)
            basic_arm = self.arm_ids[int(decide(cfg, bp, blat, mask)[0])]
        return RoutedQuestion(text, mode, self.arm_ids[choice], exp, route_ms, basic_arm, ranking=ranking)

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

    def _messages(self, text: str, mode: str, shots: list | None):
        msgs = [{"role": "system", "content": DEEP_SYSTEM if mode == "deep" else DEMO_SYSTEM}]
        for s in shots or []:
            msgs += [{"role": "user", "content": s["user"]}, {"role": "assistant", "content": s["answer"]}]
        return msgs + [{"role": "user", "content": text}]

    def stream_answer(self, arm_id: str, text: str, mode: str = "balanced", shots: list | None = None):
        arm_id = self.answer_arm(arm_id, mode)
        arm = self.full_pool.arm(arm_id)
        max_tokens = arm.max_tokens if mode not in ("fast", "economic") else min(arm.max_tokens, 384)
        yield from self._backend_for(arm_id).stream(self._messages(text, mode, shots), max_tokens=max_tokens,
                                                    temperature=0.0, thinking=arm.thinking)

    def last_cut_off(self, arm_id: str, mode: str) -> bool:
        be = self._loaded.get(self.full_pool.arm(self.answer_arm(arm_id, mode)).model)
        return getattr(be, "last_finish_reason", None) == "length"

    def generate(self, arm_id: str, text: str, mode: str = "balanced", shots: list | None = None) -> str:
        return "".join(self.stream_answer(arm_id, text, mode, shots))

    def judge_best3(self, text: str, answers: list[str]) -> int:
        """Local judge (default qwen3-4b) picks the best of three answers; returns its index (0-2)."""
        import re

        from ..data.graders import strip_thinking

        sys_ = ("You compare answers written by different assistants to the same request. Judge which answer best does "
                "what the request asks: correct, complete, and following every format instruction. Reply with only the "
                "number of the best answer: 1, 2 or 3.")
        body = "\n\n".join(f"[Answer {k + 1}]\n{a[:2500]}" for k, a in enumerate(answers))
        msgs = [{"role": "system", "content": sys_},
                {"role": "user", "content": f"[Request]\n{text[:7000]}\n\n{body}\n\nWhich answer is best? Reply 1, 2 or 3."}]
        out = "".join(self._backend_for(self.judge_arm).stream(msgs, max_tokens=8, temperature=0.0, thinking=False))
        m = re.search(r"[123]", strip_thinking(out))
        return int(m.group(0)) - 1 if m else 0
