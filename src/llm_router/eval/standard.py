"""Literature-standard routing metrics, so our results compare with published work (docs/gap_analysis.md, gap 1).

Inputs: a router's operating points (curves.PolicySet: realised quality and latency per policy per prompt), the
single-arm matrix (Q, L), the dataset of each prompt, and model sizes. Cost = latency on the CPU profile, the local
equivalent of the papers' $ cost or strong-model call share.

LLMRouterBench (Li et al. 2026, sec. 3.4), averaged over datasets d (macro):
  AvgAcc(a)       mean_d Acc(a, d)
  Gain@Random     mean_d Acc(theta*, d) / Acc(Random, d) - 1        Random = uniform random model
  Gain@Best       mean_d Acc(theta*, d) / Acc(Best, d) - 1          Best = single model with the highest AvgAcc
  Gap@Oracle      mean_d 1 - Acc(theta*, d) / Acc(Oracle, d)         Oracle = cheapest correct model per prompt
  PerfGain        AvgAcc(theta*) / AvgAcc(Best) - 1                  theta* = the router's best operating point
  CostSave        1 - Cost(theta') / Cost(Best)                      theta' = cheapest point with AvgAcc >= AvgAcc(Best)
RouteLLM (Ong et al. 2025, eqs. 4-8), generalised from two models to a pool: weak = cheapest model, strong = heaviest.
  c(p)            (latency(p) - latency(weak)) / (latency(strong) - latency(weak))   (call share for two models)
  PGR(p)          (q(p) - q(weak)) / (q(strong) - q(weak))
  APGR            mean of PGR over c in [0, 1] along the router's path (always-weak and always-strong are endpoints)
  CPT(x)          smallest c at which PGR >= x                       (random router: CPT(x) = x, APGR = 0.5)
RouterBench (Hu et al. 2024): AIQ = area under the router's non-decreasing concave hull over the single-arm latency
range, normalised (we also report our path AUC, which does not select points on test labels).
"""
from __future__ import annotations

import numpy as np

from . import curves as C


def _macro(v: np.ndarray, groups: np.ndarray) -> float:
    return float(np.mean([v[groups == g].mean() for g in np.unique(groups)]))


def _per_group(v: np.ndarray, groups: np.ndarray) -> np.ndarray:
    return np.array([v[groups == g].mean() for g in np.unique(groups)])


def references(Q: np.ndarray, L: np.ndarray, groups: np.ndarray, params_b) -> dict:
    Qz = np.where(np.isfinite(Q), Q, 0.0)
    n, A = Qz.shape
    macro_arm = np.array([_macro(Qz[:, a], groups) for a in range(A)])
    best = int(np.argmax(macro_arm))
    cheap = int(np.argmin(L.mean(0)))
    heavy = int(np.argmax(params_b))
    best_q = Qz.max(1, keepdims=True)
    cand = Qz >= best_q - 1e-9
    orc = np.argmin(np.where(cand, L, np.inf), axis=1)
    r = np.arange(n)
    return {"best": best, "cheap": cheap, "heavy": heavy,
            "q_best": Qz[:, best], "l_best": L[:, best], "q_rand": Qz.mean(1), "l_rand": L.mean(1),
            "q_oracle": Qz[r, orc], "l_oracle": L[r, orc], "q_cheap": Qz[:, cheap], "l_cheap": L[:, cheap],
            "q_heavy": Qz[:, heavy], "l_heavy": L[:, heavy]}


def llmrouterbench(ps: C.PolicySet, ref: dict, groups: np.ndarray) -> dict:
    accs = np.array([_macro(ps.Qsel[p], groups) for p in range(len(ps.Qsel))])
    costs = ps.Lsel.mean(1)
    t = int(np.argmax(accs))
    a_t = _per_group(ps.Qsel[t], groups)
    a_r, a_b, a_o = (_per_group(ref[k], groups) for k in ("q_rand", "q_best", "q_oracle"))
    avg_b = _macro(ref["q_best"], groups)
    ok = np.flatnonzero(accs >= avg_b - 1e-12)
    cost_save = float(1 - costs[ok].min() / ref["l_best"].mean()) if len(ok) else float("nan")
    safe = lambda x: np.where(x > 0, x, np.nan)
    return {"AvgAcc": float(accs[t]), "AvgAcc_best_single": avg_b, "AvgAcc_random": _macro(ref["q_rand"], groups),
            "AvgAcc_oracle": _macro(ref["q_oracle"], groups),
            "Gain@Random": float(np.nanmean(a_t / safe(a_r) - 1)), "Gain@Best": float(np.nanmean(a_t / safe(a_b) - 1)),
            "Gap@Oracle": float(np.nanmean(1 - a_t / safe(a_o))), "PerfGain": float(accs[t] / avg_b - 1),
            "CostSave": cost_save, "theta_star_latency": float(costs[t]), "best_single_latency": float(ref["l_best"].mean())}


def routellm(ps: C.PolicySet, ref: dict, grid: int = 101) -> dict:
    qw, qs = ref["q_cheap"].mean(), ref["q_heavy"].mean()
    lw, ls = ref["l_cheap"].mean(), ref["l_heavy"].mean()
    lat, q = ps.means()
    c = np.r_[0.0, (lat - lw) / (ls - lw), 1.0]
    pgr = np.r_[0.0, (q - qw) / (qs - qw), 1.0]
    order = np.argsort(c, kind="stable")
    c, pgr = np.clip(c[order], 0, None), pgr[order]
    keep = c <= 1.0 + 1e-9
    c, pgr = c[keep], pgr[keep]
    xs = np.linspace(0, 1, grid)
    curve = np.interp(xs, c, pgr)
    cpt = {}
    for x in (0.5, 0.8):
        hit = np.flatnonzero(curve >= x)
        cpt[f"CPT({int(x * 100)}%)"] = float(xs[hit[0]]) if len(hit) else float("nan")
    return {"APGR": float(curve.mean()), **cpt, "max_PGR": float(curve.max()), "weak_q": float(qw), "strong_q": float(qs)}


def aiq(ps: C.PolicySet, lo: float, hi: float) -> float:
    lat, q = ps.means()
    x, y, _ = C.envelope(lat, q)
    return C.area(x, y, lo, hi)


def recall_by_solvers(choice: np.ndarray, Q: np.ndarray, tau) -> dict:
    """Accuracy of a fixed choice per prompt, by how many models solve the prompt (score >= tau)."""
    Qz = np.where(np.isfinite(Q), Q, 0.0)
    taus = np.broadcast_to(np.asarray(tau, dtype=float), (len(Qz),))
    ok = Qz >= taus[:, None] - 1e-9
    k = ok.sum(1)
    hit = ok[np.arange(len(Qz)), choice]
    return {int(j): {"share": float((k == j).mean()), "solved": float(hit[k == j].mean()) if (k == j).any() else None}
            for j in range(Qz.shape[1] + 1)}


def choices_at(q_hat: np.ndarray, lat_hat: np.ndarray, lam: float) -> np.ndarray:
    """The arm a sweep picks at one lam (same rule as curves.sweep_tradeoff)."""
    return np.argmax(q_hat - lam * lat_hat - 1e-9 * lat_hat, axis=1)


def report(preds: dict[str, tuple[np.ndarray, np.ndarray]], Q, L, groups, params_b, tau=1.0) -> dict:
    """All standard metrics for each family. preds: family -> (predicted quality, predicted latency), per prompt and
    arm; 'oracle' may be passed as (true quality, true latency)."""
    ref = references(Q, L, groups, params_b)
    lo, hi = C.latency_range(C.single_arm_policies(Q, L, [str(a) for a in range(Q.shape[1])]))
    out = {"references": {k: ref[k] for k in ("best", "cheap", "heavy")}}
    for name, (qh, lh) in preds.items():
        ps = C.sweep_tradeoff(name, qh, lh, Q, L)
        x, y, _ = C.path_curve(ps)
        row = {**llmrouterbench(ps, ref, groups), **routellm(ps, ref), "AIQ": aiq(ps, lo, hi),
               "path_AUC": float(C.path_area(x, y, lo, hi))}
        # recall by number of solvers, at the operating point whose latency is closest to the best single model's
        p = int(np.argmin(np.abs(ps.Lsel.mean(1) - ref["l_best"].mean())))
        row["recall_by_solvers@best_single_latency"] = recall_by_solvers(choices_at(qh, lh, C.LAM_GRID[p]), Q, tau)
        row["latency_at_that_point"] = float(ps.Lsel[p].mean())
        out[name] = row
    out["best_single_recall"] = recall_by_solvers(np.full(len(Q), ref["best"]), Q, tau)
    return out
