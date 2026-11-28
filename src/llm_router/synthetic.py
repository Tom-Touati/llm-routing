"""Synthetic labelled matrix with a known planted routing signal.

Used for unit tests and for checking that the evaluation pipeline detects a real effect and
does not invent one (shuffled-label control). Never used for reported results.
"""
from __future__ import annotations

import numpy as np

from .arms import Arm, CpuProfile, ModelSpec, Pool
from .features import hand_features
from .routers.base import RouterData

USE_CASES = ["developer", "analyst", "summarization", "triage_extraction", "general_knowledge", "tool_calling"]
_WORDS = {
    "developer": "write a python function to fix this bug in the code",
    "analyst": "calculate the total revenue percentage and average profit",
    "summarization": "summarize the meeting notes and key points",
    "triage_extraction": "classify the intent of this customer message",
    "general_knowledge": "what is the capital and who wrote the book",
    "tool_calling": "call the api function tool with these arguments",
}


def synthetic_pool(n_arms: int = 4) -> Pool:
    sizes = [0.8, 1.5, 2.0, 4.0][:n_arms]
    names = [f"arm{i}" for i in range(n_arms)]
    models = {n: ModelSpec(n, "synthetic", "x.gguf", s) for n, s in zip(names, sizes)}
    arms = [Arm(n, n) for n in names]
    profiles = {n: CpuProfile(prefill_tps=300 / s, decode_tps=45 / s) for n, s in zip(names, sizes)}
    return Pool(models, arms, profiles, {"name": "hashing", "backend": "hashing"}, [])


def make_synthetic(n: int = 3000, n_arms: int = 4, d: int = 64, signal: float = 1.0, seed: int = 0,
                   pool: Pool | None = None) -> tuple[RouterData, Pool]:
    rng = np.random.default_rng(seed)
    pool = pool or synthetic_pool(n_arms)
    A = len(pool.arms)
    U = len(USE_CASES)
    uc_idx = rng.integers(0, U, n)
    difficulty = rng.normal(0, 1, n)
    centroids = rng.normal(0, 1, (U, d))
    diff_dir = rng.normal(0, 1, d)
    emb = centroids[uc_idx] + signal * 0.8 * np.outer(difficulty, diff_dir) / np.sqrt(d) * 3 + rng.normal(0, 0.6, (n, d))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    # Arm skill: bigger is better overall, but one smaller arm specialises on 'developer'.
    sizes = np.array([pool.models[a.model].params_b for a in pool.arms])
    skill = np.tile(np.log(sizes)[None, :] * 1.2, (U, 1))
    if A >= 2:
        skill[USE_CASES.index("developer"), 1] += 1.5
    sens = 1.0 + 0.4 * (1 - sizes / sizes.max())  # small arms degrade faster on hard prompts
    logits = skill[uc_idx] - signal * np.outer(difficulty, sens) + 0.3
    Q = (rng.random((n, A)) < 1 / (1 + np.exp(-logits))).astype(float)
    base_tokens = np.array([180, 150, 260, 120, 60, 90])[uc_idx]
    T = np.clip(base_tokens[:, None] * (1 + 0.15 * np.arange(A))[None, :] * rng.lognormal(0, 0.3, (n, A)), 5, 2000)
    texts = [f"{_WORDS[USE_CASES[u]]} " + " ".join(["detail"] * int(5 + 10 * max(0, diff + 1))) for u, diff in zip(uc_idx, difficulty)]
    prompt_tokens = np.array([len(t) / 3.6 for t in texts]) + 20
    L = np.column_stack([pool.profile_for_arm(a.id).latency(prompt_tokens, T[:, i]) for i, a in enumerate(pool.arms)])
    conf = -np.log1p(np.exp(-(logits + rng.normal(0, 0.8, (n, A))))) / 3  # noisy self-confidence
    data = RouterData(
        ids=np.array([f"syn-{i}" for i in range(n)]), texts=texts, use_case=np.array(USE_CASES)[uc_idx],
        source=np.array([f"src_{USE_CASES[u]}" for u in uc_idx]), emb=emb.astype(np.float32),
        hand=hand_features(texts), prompt_tokens=prompt_tokens, arm_ids=pool.arm_ids, Q=Q, D=None, T=T,
        conf=conf, L=L)
    return data, pool


def split_indices(n: int, seed: int = 0, frac=(0.7, 0.15, 0.15)):
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return p[:a], p[a:b], p[b:]
