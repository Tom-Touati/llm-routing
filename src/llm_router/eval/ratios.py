"""The three routing ratios tracked in every evaluation (user-defined, 2026-11-29).

For each question x and each model a we know the realised score q(x, a) in [0, 1] and the latency l(x, a)
(CPU profile x actual tokens, or measured wall-clock). The router picks r(x).

  heavy(x)   = the heaviest model (most parameters)                     -> reference for "how much quality we keep"
  best       = the single model with the highest mean score on this set  -> reported alongside heavy
  target(x)  = the CHEAPEST model whose answer is satisfactory: q(x, a) >= tau (tau = 1 for pass/fail graders,
               a set level for graded scores). If no model is satisfactory, the cheapest model among those
               with the highest score (nothing better was available, so paying more bought nothing).

  quality_vs_heavy   R1 = sum_x q(x, r) / sum_x q(x, heavy)       (> 1: routing beats always-heaviest)
  quality_vs_target  R2 = sum_x q(x, r) / sum_x q(x, target)      (1 = as good as the cheapest sufficient model)
  latency_vs_target  R3 = sum_x l(x, r) / sum_x l(x, target)      (1 = no wasted latency; 2 = twice the minimum)

Ratios of sums (not means of per-question ratios) so a question with a near-zero denominator cannot dominate.
Bootstrap CIs resample questions (stratified by use case when given).
"""
from __future__ import annotations

import numpy as np


def target_arm(Q: np.ndarray, L: np.ndarray, tau: float | np.ndarray = 1.0) -> np.ndarray:
    """Per question, index of the cheapest satisfactory model (see module docstring)."""
    Qf = np.where(np.isfinite(Q), Q, -np.inf)
    tau = np.broadcast_to(np.asarray(tau, dtype=float), (Q.shape[0],))
    ok = Qf >= tau[:, None] - 1e-9
    best = Qf.max(1, keepdims=True)
    fallback = Qf >= best - 1e-9
    cand = np.where(ok.any(1, keepdims=True), ok, fallback)
    return np.argmin(np.where(cand, L, np.inf), axis=1)


def default_tau(graders) -> np.ndarray:
    """tau = 1 for pass/fail graders; 0.8 for graded scores (squad F1, IFEval share, judge scores)."""
    graded = {"squad_f1", "ifeval", "judge_reference", "json_match"}
    return np.array([0.8 if g in graded else 1.0 for g in graders])


def ratios(Q, L, choice, arm_ids, params_b, tau=1.0, strata=None, B: int = 1000, seed: int = 0) -> dict:
    Q, L = np.asarray(Q, float), np.asarray(L, float)
    n = len(Q)
    r = np.arange(n)
    Qz = np.where(np.isfinite(Q), Q, 0.0)
    heavy = int(np.argmax(params_b))
    best = int(np.nanargmax(np.nanmean(Q, 0)))
    tgt = target_arm(Q, L, tau)
    qr, lr = Qz[r, choice], L[r, choice]
    parts = {"q_r": qr, "q_heavy": Qz[:, heavy], "q_best": Qz[:, best], "q_t": Qz[r, tgt], "l_r": lr, "l_t": L[r, tgt],
             "l_heavy": L[:, heavy]}

    def stat(idx):
        s = {k: v[idx].sum() for k, v in parts.items()}
        return {"quality_vs_heavy": s["q_r"] / max(s["q_heavy"], 1e-9),
                "quality_vs_best": s["q_r"] / max(s["q_best"], 1e-9),
                "quality_vs_target": s["q_r"] / max(s["q_t"], 1e-9),
                "latency_vs_target": s["l_r"] / max(s["l_t"], 1e-9),
                "latency_vs_heavy": s["l_r"] / max(s["l_heavy"], 1e-9)}

    point = stat(np.arange(n))
    rng = np.random.default_rng(seed)
    if strata is None:
        idxs = [rng.integers(0, n, n) for _ in range(B)]
    else:
        strata = np.asarray(strata)
        groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
        idxs = [np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(B)]
    boots = [stat(i) for i in idxs]
    out = {k: {"value": float(v), "ci": [float(np.quantile([b[k] for b in boots], 0.025)),
                                          float(np.quantile([b[k] for b in boots], 0.975))]} for k, v in point.items()}
    out["heavy_arm"], out["best_arm"] = arm_ids[heavy], arm_ids[best]
    out["share_target_is"] = {a: float((tgt == k).mean()) for k, a in enumerate(arm_ids)}
    taus = np.broadcast_to(np.asarray(tau, dtype=float), (n,))
    out["share_unsatisfiable"] = float((~(np.where(np.isfinite(Q), Q, -1) >= taus[:, None] - 1e-9).any(1)).mean())
    out["routed_is_target"] = float((choice == tgt).mean())
    return out
