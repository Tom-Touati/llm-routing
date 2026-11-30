"""Arms = (model weights, generation settings). The router chooses among arms, not raw models,
so 'Qwen3-4B with thinking' and 'Qwen3-4B without thinking' are separate options with
different quality, depth and latency."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .io_utils import load_yaml, repo_path


@dataclass
class ModelSpec:
    id: str
    repo: str
    file: str
    params_b: float
    family: str = ""
    license: str = ""
    chat_format: str | None = None


@dataclass
class Arm:
    id: str
    model: str
    thinking: bool = False
    max_tokens: int = 768
    temperature: float = 0.0
    deep_capable: bool = False
    logprobs: bool = False          # request token logprobs while labelling (cascade signal; halves throughput)
    subset_file: str | None = None  # label only these prompt ids (expensive arms)
    tags: list[str] = field(default_factory=list)


@dataclass
class CpuProfile:
    """Measured on laptop-like CPU settings (GPU disabled, fixed thread count)."""
    prefill_tps: float
    decode_tps: float
    load_s: float = 0.0
    overhead_s: float = 0.05

    def latency(self, prompt_tokens, output_tokens):
        return self.overhead_s + prompt_tokens / self.prefill_tps + output_tokens / self.decode_tps


@dataclass
class Pool:
    models: dict[str, ModelSpec]
    arms: list[Arm]
    profiles: dict[str, CpuProfile]
    embedder: dict
    judges: list[dict]

    @property
    def arm_ids(self) -> list[str]:
        return [a.id for a in self.arms]

    def arm(self, arm_id: str) -> Arm:
        return next(a for a in self.arms if a.id == arm_id)

    def profile_for_arm(self, arm_id: str) -> CpuProfile:
        return self.profiles[self.arm(arm_id).model]

    def subset(self, arm_ids: list[str]) -> "Pool":
        arms = [a for a in self.arms if a.id in arm_ids]
        models = {a.model: self.models[a.model] for a in arms}
        return Pool(models, arms, {m: self.profiles[m] for m in models if m in self.profiles}, self.embedder, self.judges)


def default_profile(params_b: float) -> CpuProfile:
    """Rough prior for a Q4 GGUF on an 8-core laptop, replaced by measured numbers when available."""
    return CpuProfile(prefill_tps=max(25.0, 260.0 / max(params_b, 0.3)),
                      decode_tps=max(3.0, 40.0 / max(params_b, 0.3) ** 0.85))


def load_pool(config_path: str | Path | None = None, profile_path: str | Path | None = None,
              arm_ids: list[str] | None = None) -> Pool:
    cfg = load_yaml(config_path or repo_path("configs", "models.yaml"))
    models = {m["id"]: ModelSpec(**m) for m in cfg["models"] + cfg.get("extra_models", [])}
    arms = [Arm(**a) for a in cfg["arms"]]
    if arm_ids:  # extra (same-size comparison) arms only when asked for by id
        arms = [a for a in arms + [Arm(**x) for x in cfg.get("extra_arms", [])] if a.id in arm_ids]
    profiles = {mid: default_profile(spec.params_b) for mid, spec in models.items()}
    # LLMR_CPU_PROFILE lets an evaluation pin the speed profile (results depend on the machine's relative speeds)
    ppath = Path(profile_path or os.environ.get("LLMR_CPU_PROFILE") or repo_path("artifacts", "cpu_profile.json"))
    if ppath.exists():
        measured = json.loads(ppath.read_text())
        for mid, p in measured.get("models", {}).items():
            if mid in profiles:
                profiles[mid] = CpuProfile(**{k: p[k] for k in ("prefill_tps", "decode_tps", "load_s", "overhead_s") if k in p})
    return Pool(models, arms, profiles, cfg.get("embedder", {}), cfg.get("judges", []))
