"""Deterministic splits, near-duplicate removal and group hold-outs.

Splits are a pure function of the prompt id (hash), stratified by (use_case, source), so every
router and every re-run sees exactly the same train/val/test sets.
"""
from __future__ import annotations

import hashlib

import numpy as np


def split_assign(ids, strata, seed: int = 13, frac=(0.70, 0.15, 0.15)) -> np.ndarray:
    ids, strata = np.asarray(ids), np.asarray(strata)
    out = np.empty(len(ids), dtype=object)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        order = sorted(idx, key=lambda i: hashlib.sha1(f"{seed}:{ids[i]}".encode()).hexdigest())
        n = len(order)
        a, b = int(round(frac[0] * n)), int(round((frac[0] + frac[1]) * n))
        for j, i in enumerate(order):
            out[i] = "train" if j < a else ("val" if j < b else "test")
    return out


def near_duplicates(emb: np.ndarray, split: np.ndarray, thresh: float = 0.95) -> np.ndarray:
    """Mask of val/test rows whose embedding is within `thresh` cosine of some train row (or of
    an earlier val row for test), which would leak answers through kNN-style routers."""
    split = np.asarray(split)
    drop = np.zeros(len(split), dtype=bool)
    ref = emb[split == "train"]
    for name in ("val", "test"):
        idx = np.flatnonzero(split == name)
        if len(idx) == 0 or len(ref) == 0:
            continue
        for s in range(0, len(idx), 1024):
            chunk = idx[s : s + 1024]
            sims = emb[chunk] @ ref.T
            drop[chunk] |= sims.max(axis=1) >= thresh
        ref = np.vstack([ref, emb[idx[~drop[idx]]]])
    return drop


def leave_one_group_out(groups):
    groups = np.asarray(groups)
    for g in np.unique(groups):
        yield g, np.flatnonzero(groups != g), np.flatnonzero(groups == g)
