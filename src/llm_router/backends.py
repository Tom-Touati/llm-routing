"""Inference backends.

- ServerBackend: any OpenAI-compatible endpoint, in practice `llama-server` from llama.cpp.
  Used for labelling on the GPU box, and as the demo backend when the bundled llama.cpp of
  llama-cpp-python is too old for a model architecture.
- LlamaCppBackend: in-process llama-cpp-python, CPU, for the demo laptop.

Both render the model's own chat template with `enable_thinking` set per arm, so a
thinking-off arm behaves the same in labelling and in the demo.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class GenResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    finish_reason: str = ""
    mean_logprob: float | None = None
    min_logprob: float | None = None
    extras: dict = field(default_factory=dict)


def _logprob_stats(lps: list[float]) -> tuple[float | None, float | None]:
    lps = [x for x in lps if x is not None and math.isfinite(x)]
    if not lps:
        return None, None
    return sum(lps) / len(lps), min(lps)


class ServerBackend:
    def __init__(self, base_url: str, model_name: str = "default", timeout: float = 600.0):
        import requests
        from requests.adapters import HTTPAdapter

        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout
        self.session = requests.Session()
        # Labelling uses up to ~64 concurrent requests; the default pool (10) would serialise them.
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=128)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def health(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def generate(self, messages: list[dict], max_tokens: int = 768, temperature: float = 0.0,
                 thinking: bool = False, logprobs: bool = True, seed: int = 0,
                 template_kwargs: dict | None = None) -> GenResult:
        body = {
            "model": self.model_name, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "seed": seed, "logprobs": logprobs,
            "chat_template_kwargs": {"enable_thinking": thinking, **(template_kwargs or {})},
        }
        t0 = time.time()
        r = self.session.post(f"{self.base_url}/v1/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        out = r.json()
        dt = time.time() - t0
        ch = out["choices"][0]
        msg = ch.get("message", {})
        text = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        lp_content = ((ch.get("logprobs") or {}).get("content")) or []
        mean_lp, min_lp = _logprob_stats([t.get("logprob") for t in lp_content])
        usage = out.get("usage", {})
        return GenResult(text=text, prompt_tokens=int(usage.get("prompt_tokens", 0)),
                         completion_tokens=int(usage.get("completion_tokens", 0)), latency_s=dt,
                         finish_reason=ch.get("finish_reason", ""), mean_logprob=mean_lp, min_logprob=min_lp,
                         extras={"reasoning": reasoning} if reasoning else {})

    def stream(self, messages: list[dict], max_tokens: int = 768, temperature: float = 0.0,
               thinking: bool = False) -> Iterator[str]:
        body = {"model": self.model_name, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                "stream": True, "chat_template_kwargs": {"enable_thinking": thinking}}
        self.last_finish_reason = None
        with self.session.post(f"{self.base_url}/v1/chat/completions", json=body, stream=True, timeout=self.timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ch0 = json.loads(data)["choices"][0]
                if ch0.get("finish_reason"):
                    self.last_finish_reason = ch0["finish_reason"]
                piece = (ch0.get("delta") or {}).get("content") or ""
                if piece:
                    yield piece


class LlamaCppBackend:
    """In-process CPU inference. Renders the GGUF's own Jinja chat template so `thinking`
    can be switched exactly as llama-server's chat_template_kwargs does."""

    def __init__(self, model_path: str, n_ctx: int = 8192, n_threads: int | None = None):
        from llama_cpp import Llama

        self.llm = Llama(model_path=model_path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)
        self._template = self.llm.metadata.get("tokenizer.chat_template")
        self._bos = self._eos = ""
        try:
            self._bos = self.llm.detokenize([self.llm.token_bos()]).decode("utf-8", "ignore")
            self._eos = self.llm.detokenize([self.llm.token_eos()]).decode("utf-8", "ignore")
        except Exception:
            pass

    def render(self, messages: list[dict], thinking: bool) -> str:
        import jinja2

        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **{k: v for k, v in kw.items() if k == "indent"})
        tmpl = env.from_string(self._template)
        return tmpl.render(messages=messages, add_generation_prompt=True, enable_thinking=thinking,
                           bos_token=self._bos, eos_token=self._eos, tools=None)

    def count_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))

    def stream(self, messages: list[dict], max_tokens: int = 768, temperature: float = 0.0,
               thinking: bool = False) -> Iterator[str]:
        prompt = self.render(messages, thinking)
        self.last_finish_reason = None
        for chunk in self.llm.create_completion(prompt, max_tokens=max_tokens, temperature=temperature,
                                                stream=True):
            if chunk["choices"][0].get("finish_reason"):
                self.last_finish_reason = chunk["choices"][0]["finish_reason"]
            piece = chunk["choices"][0].get("text", "")
            if piece:
                yield piece

    def generate(self, messages: list[dict], max_tokens: int = 768, temperature: float = 0.0,
                 thinking: bool = False, logprobs: bool = False, seed: int = 0) -> GenResult:
        prompt = self.render(messages, thinking)
        t0 = time.time()
        out = self.llm.create_completion(prompt, max_tokens=max_tokens, temperature=temperature, seed=seed,
                                         logprobs=1 if logprobs else None)
        dt = time.time() - t0
        ch = out["choices"][0]
        lps = ((ch.get("logprobs") or {}).get("token_logprobs")) or []
        mean_lp, min_lp = _logprob_stats(lps)
        u = out.get("usage", {})
        return GenResult(ch.get("text", ""), int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)), dt,
                         ch.get("finish_reason", ""), mean_lp, min_lp)
