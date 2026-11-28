"""Statistics: stratified paired bootstrap, paired permutation test, Holm correction, calibration."""
from __future__ import annotations

import numpy as np


def stratified_bootstrap_weights(strata: np.ndarray, B: int = 1000, seed: int = 0) -> np.ndarray:
    """(B, n) resampling counts; each stratum (use case) keeps its size, so the use-case mix of
    every resample matches the test set."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    n = len(strata)
    W = np.zeros((B, n), dtype=np.float64)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        draws = rng.integers(0, len(idx), size=(B, len(idx)))
        for b in range(B):
            np.add.at(W[b], idx[draws[b]], 1.0)
    return W


def ci(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    return float(np.quantile(x, alpha / 2)), float(np.quantile(x, 1 - alpha / 2))


def paired_permutation_pvalue(d: np.ndarray, n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided sign-flip test of mean(d) = 0 for paired per-prompt differences."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    count = 0
    chunk = 2000
    for s in range(0, n_perm, chunk):
        m = min(chunk, n_perm - s)
        signs = rng.choice([-1.0, 1.0], size=(m, len(d)))
        count += int((np.abs((signs * d).mean(1)) >= obs - 1e-15).sum())
    return (count + 1) / (n_perm + 1)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def cohens_dz(d: np.ndarray) -> float:
    d = np.asarray(d, dtype=float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("nan")


def ece(pred: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    pred, y = np.asarray(pred).ravel(), np.asarray(y).ravel()
    ok = np.isfinite(pred) & np.isfinite(y)
    pred, y = pred[ok], y[ok]
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(pred, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.mean() * abs(pred[m].mean() - y[m].mean())
    return float(total)


def brier(pred: np.ndarray, y: np.ndarray) -> float:
    pred, y = np.asarray(pred).ravel(), np.asarray(y).ravel()
    ok = np.isfinite(pred) & np.isfinite(y)
    return float(np.mean((pred[ok] - y[ok]) ** 2))
