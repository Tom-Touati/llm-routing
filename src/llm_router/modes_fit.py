"""Fit each mode's operating point on the validation split (never on test).

  balanced  lam at the knee of the router's validation curve (max distance above the chord
            between its cheapest and best points, in normalised units)
  fast      latency budget = product requirement; a safety factor on *predicted* latency is
            fitted so that >= target_share of realised latencies meet the budget
  accurate  beta (uncertainty penalty) maximising realised validation quality
  deep      fixed weights (depth vs correctness), tiny latency penalty
"""
from __future__ import annotations

import numpy as np

from .arms import Pool
from .eval import curves as C
from .policy import ModeConfig, arm_mask, decide, predicted_latency
from .routers.base import QualityRouter, RouterData


def _realised(choice, data: RouterData):
    r = np.arange(len(choice))
    return np.nan_to_num(data.Q[r, choice]), data.L[r, choice]


def fit_modes(router: QualityRouter, val: RouterData, pool: Pool, fast_budget_s: float | None = None,
              target_share: float = 0.9, balanced: dict | None = None) -> dict[str, ModeConfig]:
    """`balanced`: {"time_curve": "log_ratio", "per_doubling": k} sets balanced by a stated exchange rate (quality per
    doubling of the wait) instead of the knee of the validation curve in seconds."""
    pred = router.predict(val)
    lat = predicted_latency(pool, val.arm_ids, val.prompt_tokens, pred.tokens)
    deep_cap = [pool.arm(a).deep_capable for a in val.arm_ids]
    std_mask = arm_mask(ModeConfig("x", "tradeoff"), val.arm_ids, deep_cap)

    # balanced: knee
    pts = []
    for lam in C.LAM_GRID:
        ch = decide(ModeConfig("b", "tradeoff", lam=lam), pred, lat, std_mask)
        q, l = _realised(ch, val)
        pts.append((lam, l.mean(), q.mean()))
    pts = np.array(pts)
    lo_l, hi_l = pts[:, 1].min(), pts[:, 1].max()
    lo_q, hi_q = pts[:, 2].min(), pts[:, 2].max()
    ln = (pts[:, 1] - lo_l) / max(hi_l - lo_l, 1e-9)
    qn = (pts[:, 2] - lo_q) / max(hi_q - lo_q, 1e-9)
    knee = int(np.argmax(qn - ln))
    lam_bal = float(pts[knee, 0])

    # fast: budget with a safety factor on predicted latency
    single_lat = np.nanmean(val.L, axis=0)
    budget = fast_budget_s or float(np.median(single_lat[std_mask]))
    best_s = 1.0
    for best_s in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):     # the largest safety factor that keeps the promise
        ch = decide(ModeConfig("fast", "budget", budget_s=budget * best_s, lam=1e-3), pred, lat, std_mask)
        if float((_realised(ch, val)[1] <= budget).mean()) >= target_share:
            break
    fast = ModeConfig("fast", "budget", budget_s=budget * best_s, lam=1e-3,
                      notes=f"product budget {budget:.2f}s; safety factor {best_s} on predicted latency; target {target_share:.0%} within budget")

    # accurate: uncertainty penalty
    best = (0.0, -1.0)
    for beta in (0.0, 0.25, 0.5, 1.0, 2.0):
        ch = decide(ModeConfig("a", "conservative", beta=beta, lam=1e-4), pred, lat, std_mask)
        q, _ = _realised(ch, val)
        if q.mean() > best[1] + 1e-9:
            best = (beta, q.mean())
    accurate = ModeConfig("accurate", "conservative", beta=best[0], lam=1e-4)

    deep = ModeConfig("deep", "depth", w_depth=0.5, lam=1e-4)
    if balanced and balanced.get("time_curve") == "log_ratio":
        k, lam, beyond = float(balanced["per_doubling"]), float(balanced.get("lam", 0.0)), float(balanced.get("beyond_s", 0.0))
        extra = f" + {lam:.2f} per second beyond {beyond:.0f}s" if lam > 0 else ""
        balanced = ModeConfig("balanced", "tradeoff", time_curve="log_ratio", per_doubling=k, lam=lam, beyond_s=beyond,
                              max_gap=balanced.get("max_gap"),
                              notes=f"stated rule: give up at most {k:.2f} quality per doubling of the wait{extra} "
                                    f"(knee in seconds would be lam = {lam_bal:.4f})")
    else:
        balanced = ModeConfig("balanced", "tradeoff", lam=lam_bal, max_gap=(balanced or {}).get("max_gap"),
                              notes="knee of validation curve")
    return {"fast": fast, "balanced": balanced, "accurate": accurate, "deep": deep}, {"fast_budget_s": budget}


def evaluate_modes(router: QualityRouter, data: RouterData, pool: Pool, modes: dict[str, ModeConfig]) -> dict:
    """Realised behaviour of each mode on a split: quality, depth, latency, budget compliance, arm mix."""
    pred = router.predict(data)
    lat = predicted_latency(pool, data.arm_ids, data.prompt_tokens, pred.tokens)
    deep_cap = [pool.arm(a).deep_capable for a in data.arm_ids]
    out = {}
    for name, cfg in modes.items():
        mask = arm_mask(cfg, data.arm_ids, deep_cap)
        ch = decide(cfg, pred, lat, mask)
        r = np.arange(len(ch))
        q = np.nan_to_num(data.Q[r, ch])
        l = data.L[r, ch]
        d = None if data.D is None else data.D[r, ch]
        mix = {a: float((ch == i).mean()) for i, a in enumerate(data.arm_ids)}
        out[name] = {"quality": float(q.mean()), "latency_mean_s": float(l.mean()), "latency_p90_s": float(np.quantile(l, 0.9)),
                     "depth": None if d is None or not np.isfinite(d).any() else float(np.nanmean(d)),
                     "arm_mix": mix, "config": cfg.to_dict()}
        if cfg.kind == "budget":
            budget = float(cfg.notes.split("budget ")[1].split("s")[0]) if "budget " in cfg.notes else cfg.budget_s
            out[name]["share_within_budget"] = float((l <= budget).mean())
            out[name]["budget_s"] = budget
    return out
