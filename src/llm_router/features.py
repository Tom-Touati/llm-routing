"""Prompt featurisation: a frozen sentence embedder plus cheap hand-crafted features.

The router only ever sees the user's message (`route_text`), never the benchmark's format
instructions, so what it learns transfers to free-form questions at demo time.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np

# ----------------------------------------------------------------------------- hand features

_KEYWORDS = {
    "code": r"\b(python|function|code|def |class |bug|error|traceback|sql|query|regex|implement|compile|script|api|json)\b",
    "math": r"\b(calculate|compute|how many|how much|percent|percentage|total|sum|average|ratio|equation|solve|probability|profit|revenue)\b",
    "summarize": r"\b(summari[sz]e|summary|tl;?dr|key points|recap|minutes)\b",
    "classify": r"\b(classify|category|categori[sz]e|intent|label|which department|route this|triage)\b",
    "extract": r"\b(extract|fields|structured|parse|entities)\b",
    "tool": r"\b(tool|function call|call the|api call|available functions)\b",
    "rewrite": r"\b(rewrite|rephrase|draft|email|polish|tone|formal|make it|edit)\b",
    "explain": r"\b(explain|why|how does|what is|describe|compare|difference)\b",
    "reasoning": r"\b(step by step|prove|reason|logic|puzzle|if and only if|deduce)\b",
}


def hand_features(texts: list[str]) -> np.ndarray:
    rows = []
    for t in texts:
        low = t.lower()
        n_chars = len(t)
        n_words = len(t.split())
        digits = sum(c.isdigit() for c in t)
        row = [
            np.log1p(n_chars),
            np.log1p(n_words),
            digits / max(n_chars, 1),
            t.count("\n") / max(n_words, 1),
            float("```" in t or bool(re.search(r"^\s{4}\S", t, re.M))),
            float("?" in t),
        ]
        row += [float(bool(re.search(p, low))) for p in _KEYWORDS.values()]
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


HAND_FEATURE_NAMES = ["log_chars", "log_words", "digit_ratio", "newline_ratio", "has_code_block", "has_question"] + [
    f"kw_{k}" for k in _KEYWORDS
]

# ----------------------------------------------------------------------------- embedder


class Embedder:
    """Wrapper over fastembed (ONNX, no torch) with sentence-transformers and hashing fallbacks.

    The hashing backend exists only for tests and offline smoke runs; it is never used for
    reported results.
    """

    def __init__(self, name: str = "BAAI/bge-small-en-v1.5", backend: str = "fastembed", cache_dir: str | None = None,
                 center: np.ndarray | None = None, n_threads: int | None = None):
        self.name, self.backend = name, backend
        self._model = None
        self.cache_dir = cache_dir
        # Optional centring vector (train mean of the unit-normalised embeddings). Mean-pooled LLM hidden
        # states share a large common direction; removing it makes cosine similarity informative.
        self.center = None if center is None else np.asarray(center, dtype=np.float32)
        self.n_threads = n_threads

    def _load(self):
        if self._model is not None:
            return
        if self.backend == "fastembed":
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.name, cache_dir=self.cache_dir)
        elif self.backend == "sentence_transformers":
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device="cpu")
        elif self.backend == "hashing":
            self._model = "hashing"
        elif self.backend == "server":
            # name = "<label>@<base_url>": an OpenAI-compatible /v1/embeddings endpoint, e.g. llama-server
            # started with --embeddings --pooling mean on one of the routed LLMs (the model's own view).
            import requests

            self._model = requests.Session()
            self._url = self.name.split("@", 1)[1].rstrip("/")
        elif self.backend == "llamacpp":
            # name = "<label>@<model id or .gguf path>": the same mean-pooled hidden state as the
            # llama-server --embeddings --pooling mean endpoint used offline, computed in-process on CPU.
            from llama_cpp import LLAMA_POOLING_TYPE_MEAN, Llama

            from .io_utils import repo_path

            target = self.name.split("@", 1)[1]
            path = target if target.endswith(".gguf") else str(repo_path("models", f"{target}.gguf"))
            self._model = Llama(model_path=path, embedding=True, pooling_type=LLAMA_POOLING_TYPE_MEAN,
                                n_ctx=8192, n_batch=8192, n_ubatch=8192, n_threads=self.n_threads, verbose=False)
        else:
            raise ValueError(self.backend)

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        self._load()
        if self.backend == "fastembed":
            embs = np.asarray(list(self._model.embed(texts, batch_size=batch_size)), dtype=np.float32)
        elif self.backend == "sentence_transformers":
            embs = self._model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
        elif self.backend == "server":
            out = []
            for i in range(0, len(texts), 16):
                r = self._model.post(f"{self._url}/v1/embeddings", json={"input": [t[:6000] for t in texts[i:i + 16]]}, timeout=600)
                r.raise_for_status()
                out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
            embs = np.asarray(out, dtype=np.float32)
        elif self.backend == "llamacpp":
            embs = np.asarray([self._model.embed(t[:6000]) for t in texts], dtype=np.float32)
        else:
            embs = np.stack([_hash_embed(t) for t in texts])
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        embs = embs / np.maximum(norms, 1e-8)
        if self.center is not None:
            embs = embs - self.center[None, :]
            embs = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)
        return embs.astype(np.float32)


def _hash_embed(text: str, dim: int = 256) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    toks = re.findall(r"\w+", text.lower())
    for a, b in zip(toks, toks[1:] + [""]):
        for tok in (a, a + "_" + b):
            h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
            v[h % dim] += 1.0 if (h >> 8) & 1 else -1.0
    return v


@lru_cache(maxsize=4)
def get_embedder(name: str, backend: str) -> Embedder:
    return Embedder(name, backend)


def approx_tokens(text: str) -> int:
    """Cheap token estimate used only when a real tokenizer count is unavailable."""
    return max(1, int(len(text) / 3.6))
