"""Generation: load the chosen model on demand (llama-cpp on CPU, or a llama-server per model) and stream its answer."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from ..arms import Pool
from ..io_utils import repo_path

# Concise by default: the router's length (and so latency) predictions were learned on benchmark answers, which are
# compact; a generic "be helpful" prompt makes small models write long essays.
SYSTEM = ("You are a helpful assistant for employees of a large company. Answer accurately and concisely: give the "
          "answer first, then only the explanation that is needed. For code, give the code with at most two sentences "
          "of explanation.")
DEEP_SYSTEM = ("You are a helpful assistant for employees of a large company. Think the problem through and give a "
               "thorough, well-structured answer.")
FAST_MAX_TOKENS = 384


class ModelRunner:
    """Keeps at most `max_resident` models in memory (least recently used goes first; 0 = no limit)."""

    def __init__(self, pool: Pool, backend: str = "auto", models_dir: str | Path | None = None,
                 server_urls: dict[str, str] | None = None, n_threads: int | None = None,
                 max_resident: int = 0, n_ctx: int = 4096):
        self.pool = pool                                   # includes the thinking variants used by deep mode
        self.kind, self.models_dir = backend, Path(models_dir or repo_path("models"))
        self.server_urls, self.n_threads = server_urls or {}, n_threads
        self.max_resident, self.n_ctx = max_resident, n_ctx
        self._loaded: OrderedDict[str, object] = OrderedDict()

    def is_loaded(self, arm_id: str) -> bool:
        return self.pool.arm(arm_id).model in self._loaded

    def backend(self, arm_id: str):
        model_id = self.pool.arm(arm_id).model
        if model_id in self._loaded:
            self._loaded.move_to_end(model_id)
            return self._loaded[model_id]
        while self.max_resident and len(self._loaded) >= self.max_resident:
            self._loaded.popitem(last=False)
        kind = self.kind if self.kind != "auto" else ("server" if model_id in self.server_urls else "llama_cpp")
        if kind == "server":
            from ..backends import ServerBackend

            be = ServerBackend(self.server_urls[model_id])
        else:
            from ..backends import LlamaCppBackend

            be = LlamaCppBackend(str(self.models_dir / f"{model_id}.gguf"), n_ctx=self.n_ctx, n_threads=self.n_threads)
        self._loaded[model_id] = be
        return be

    def warm_up(self, arm_ids: list[str]) -> None:
        for a in arm_ids[: self.max_resident or None]:
            self.backend(a)

    def answering_arm(self, arm_id: str, mode: str) -> str:
        """Deep mode upgrades the chosen model to its thinking variant when one is configured."""
        if mode == "deep":
            base = self.pool.arm(arm_id)
            for a in self.pool.arms:
                if a.model == base.model and a.thinking and a.deep_capable:
                    return a.id
        return arm_id

    def stream(self, arm_id: str, text: str, mode: str = "balanced"):
        arm = self.pool.arm(self.answering_arm(arm_id, mode))
        max_tokens = min(arm.max_tokens, FAST_MAX_TOKENS) if mode == "fast" else arm.max_tokens
        messages = [{"role": "system", "content": DEEP_SYSTEM if mode == "deep" else SYSTEM},
                    {"role": "user", "content": text}]
        yield from self.backend(arm.id).stream(messages, max_tokens=max_tokens, temperature=0.0, thinking=arm.thinking)

    def cut_off(self, arm_id: str, mode: str) -> bool:
        be = self._loaded.get(self.pool.arm(self.answering_arm(arm_id, mode)).model)
        return getattr(be, "last_finish_reason", None) == "length"
