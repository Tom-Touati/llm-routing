"""Economic / balanced / performance modes for the density-aware router (prereg_answer_space.md, exploratory).

Each mode has its own thresholds, all fitted on validation data:
  lam        quality points traded per second of predicted latency
  kappa      uncertainty penalty: utility = q - kappa * (sigma - mean_a sigma) - lam * latency
  tau        sparsity threshold on the neighbourhood's similarity mass m(x): when m(x) < tau the question is
             'sparse' and only models with at least `min_params_sparse` billion parameters may answer
Targets (validation):
  economic     best quality with mean latency <= the always-mid-model latency (econ_ref arm)
  balanced     best quality - lam_knee * latency, lam_knee = knee of the router's own curve
  performance  best quality with mean latency <= the always-largest-model latency (perf_ref arm)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np


@dataclass
class DensityMode:
    name: str
    lam: float
    kappa: float
    tau: float
    min_params_sparse: float

    def to_dict(self):
        return asdict(self)


def decide_density(mode: DensityMode, q, sigma, mass, lat, params_b) -> np.ndarray:
    u = q - mode.kappa * (sigma - sigma.mean(1, keepdims=True)) - mode.lam * lat
    sparse = mass < mode.tau
    allowed = np.ones_like(u, dtype=bool)
    strong = np.asarray(params_b) >= mode.min_params_sparse
    if strong.any():
        allowed[sparse] = strong[None, :]
    u = np.where(allowed, u, -np.inf) - 1e-9 * lat
    return np.argmax(u, axis=1)


def realised(choice, Q, L):
    r = np.arange(len(choice))
    return float(np.nanmean(Q[r, choice])), float(np.mean(L[r, choice]))


def fit_modes(q, sigma, mass, lat, Q, L, arm_ids, params_b, econ_ref: str, perf_ref: str) -> dict[str, DensityMode]:
    """Grid search on validation predictions (q, sigma, mass, predicted lat) and realised (Q, L)."""
    taus = [0.0] + list(np.quantile(mass, [0.1, 0.2, 0.33, 0.5]))
    grid = list(product([0.0, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08], [0.0, 0.5, 1.0, 2.0], taus, [1.5, 3.0]))
    res = []
    for lam, kappa, tau, mp in grid:
        m = DensityMode("x", lam, kappa, float(tau), mp)
        c = decide_density(m, q, sigma, mass, lat, params_b)
        res.append((m, *realised(c, Q, L)))
    lat_econ = float(np.mean(L[:, arm_ids.index(econ_ref)]))
    lat_perf = float(np.mean(L[:, arm_ids.index(perf_ref)]))
    best = lambda cands, key: max(cands, key=key)[0]
    econ = best([r for r in res if r[2] <= lat_econ] or res, key=lambda r: (r[1], -r[2]))
    perf = best([r for r in res if r[2] <= lat_perf] or res, key=lambda r: (r[1], -r[2]))
    # balanced: knee of the (latency, quality) frontier = max quality - lam_knee * latency, with lam_knee the
    # slope between the economic and performance operating points.
    qe, le = realised(decide_density(econ, q, sigma, mass, lat, params_b), Q, L)
    qp, lp = realised(decide_density(perf, q, sigma, mass, lat, params_b), Q, L)
    slope = (qp - qe) / max(lp - le, 1e-6)
    bal = best(res, key=lambda r: r[1] - slope * r[2])
    out = {}
    for name, m in (("economic", econ), ("balanced", bal), ("performance", perf)):
        out[name] = DensityMode(name, m.lam, m.kappa, m.tau, m.min_params_sparse)
    return out
