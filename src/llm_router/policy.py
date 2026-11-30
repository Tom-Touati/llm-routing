"""Routing modes: turn predicted (quality, depth, latency) per arm into one choice per prompt.

One trained predictor serves every mode; the mode only changes the objective.

  fast      maximise quality subject to predicted latency <= budget_s (fallback: fastest arm)
  balanced  maximise quality - lam * latency (lam fitted at the knee of the validation curve)
  accurate  maximise a lower confidence bound q - beta * std, latency only as a tie-break
  deep      maximise w_depth * depth + (1 - w_depth) * quality, small latency penalty;
            may use thinking-enabled arms that the other modes exclude
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .arms import Pool
from .routers.base import Prediction


@dataclass
class ModeConfig:
    name: str
    kind: str                      # budget | tradeoff | conservative | depth | economy
    lam: float = 0.0               # quality points (0-1 scale) traded per second of latency
    budget_s: float = 5.0
    beta: float = 1.0
    w_depth: float = 0.5
    margin: float = 0.1            # economy: accept any model within this chance of being right of the best one
    time_curve: str = "seconds"    # tradeoff: "seconds" (q - lam * seconds) or "log_ratio" (q - per_doubling *
                                   # log2(seconds / fastest model's seconds): the same choices on any machine speed)
    per_doubling: float = 0.0      # log_ratio: quality given up at most for each doubling of the wait
    beyond_s: float = 0.0          # log_ratio: plus lam per second of the wait beyond this many seconds (lam = 0: none)
    max_gap: float | None = None   # quality guard: never a model predicted more than this below the best allowed one
    scale_x: float = 0.0           # time_curve "scaled": q x (1 + scale_x (2 time score - 1)), time score =
                                   # 1 - log2(slowdown)/3 clipped to [0, 1]: the fastest model x (1 + scale_x), a model
                                   # 8x slower or more x (1 - scale_x)
    allowed_arms: list[str] | None = None   # None = all non-deep arms (deep mode: all arms)
    notes: str = ""

    def to_dict(self):
        return asdict(self)


DEFAULT_MODES = {
    "fast": ModeConfig("fast", "budget", budget_s=4.0, lam=1e-3),
    "balanced": ModeConfig("balanced", "tradeoff", lam=0.01),
    "accurate": ModeConfig("accurate", "conservative", beta=1.0, lam=1e-4),
    "deep": ModeConfig("deep", "depth", w_depth=0.5, lam=1e-4),
}


def predicted_latency(pool: Pool, arm_ids: list[str], prompt_tokens: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    out = np.empty_like(tokens, dtype=float)
    for a, arm_id in enumerate(arm_ids):
        out[:, a] = pool.profile_for_arm(arm_id).latency(prompt_tokens, tokens[:, a])
    return out


def arm_mask(mode: ModeConfig, arm_ids: list[str], deep_capable: list[bool]) -> np.ndarray:
    if mode.allowed_arms is not None:
        return np.array([a in mode.allowed_arms for a in arm_ids])
    if mode.kind == "depth":
        return np.ones(len(arm_ids), dtype=bool)
    m = ~np.asarray(deep_capable, dtype=bool)
    return m if m.any() else np.ones(len(arm_ids), dtype=bool)


def slowdown(lat: np.ndarray) -> np.ndarray:
    """Each model's time over the fastest model's time for the same question (>= 1)."""
    lat = np.maximum(np.asarray(lat, float), 1e-3)
    return lat / lat.min(axis=-1, keepdims=True)


def utility(mode: ModeConfig, pred: Prediction, lat: np.ndarray) -> np.ndarray:
    q = pred.q
    if mode.kind == "tradeoff":
        if mode.time_curve == "log_ratio":
            return q - mode.per_doubling * np.log2(slowdown(lat)) - mode.lam * np.maximum(0.0, lat - mode.beyond_s)
        if mode.time_curve == "scaled":
            return q * time_factor(mode, lat)
        return q - mode.lam * lat
    if mode.kind == "budget":
        u = q - mode.lam * lat
        feasible = lat <= mode.budget_s
        # Infeasible arms are pushed below every feasible one; if nothing is feasible the
        # fastest arm wins because the penalty grows with latency.
        return np.where(feasible, u, -10.0 - lat)
    if mode.kind == "conservative":
        sd = pred.q_std if pred.q_std is not None else np.zeros_like(q)
        return q - mode.beta * sd - mode.lam * lat
    if mode.kind == "depth":
        d = pred.depth if pred.depth is not None else q
        return mode.w_depth * d + (1 - mode.w_depth) * q - mode.lam * lat
    if mode.kind == "economy":
        # the cheapest model whose chance of being right is within `margin` of the best model's
        good = q >= np.max(q, axis=1, keepdims=True) - mode.margin
        return np.where(good, -lat, -1e3 - lat)
    raise ValueError(mode.kind)


def time_factor(mode: ModeConfig, lat: np.ndarray) -> np.ndarray:
    """time_curve "scaled": the factor each model's accuracy score is multiplied by, from 1 + scale_x (the fastest
    model) down to 1 - scale_x (8x slower or more)."""
    s = np.clip(1 - np.log2(slowdown(lat)) / 3.0, 0.0, 1.0)
    return 1 + mode.scale_x * (2 * s - 1)


def within_gap(mode: ModeConfig, q: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """(n, A) True where a model passes the quality guard (predicted within max_gap of the best allowed model)."""
    q = np.asarray(q, float)
    if mode.max_gap is None:
        return np.ones(q.shape, bool)
    allowed = q if mask is None else np.where(np.asarray(mask, bool)[None, :], q, -np.inf)
    return q >= allowed.max(axis=1, keepdims=True) - mode.max_gap - 1e-12


def decide(mode: ModeConfig, pred: Prediction, lat: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    if mode.kind == "economy" and mask is not None:     # "the best model" means the best allowed one
        pred = replace(pred, q=np.where(mask[None, :], pred.q, -np.inf))
    u = utility(mode, pred, lat)
    if mask is not None:
        u = np.where(mask[None, :], u, -np.inf)
    if mode.max_gap is not None:
        u = np.where(within_gap(mode, pred.q, mask), u, -np.inf)
    # Ties (common for table-based routers) go to the faster arm.
    u = u - 1e-9 * lat
    return np.argmax(u, axis=1)


@dataclass
class RouteExplanation:
    mode: str
    chosen_arm: str
    q: dict
    latency_s: dict
    depth: dict | None
    reason: str
    extras: dict = field(default_factory=dict)


def explain(mode: ModeConfig, arm_ids: list[str], pred_row: Prediction, lat_row: np.ndarray, choice: int,
            mask: np.ndarray | None = None, time_scale: float = 1.0,
            time_offset: np.ndarray | None = None) -> RouteExplanation:
    """time_scale and time_offset (per arm) convert the decision's seconds into the seconds shown on this machine
    (serve/timing.py, relative timing): shown = decision seconds x scale + offset."""
    q = {a: float(pred_row.q[0, i]) for i, a in enumerate(arm_ids)}
    off = np.zeros(len(arm_ids)) if time_offset is None else np.asarray(time_offset, float)
    lat = {a: float(lat_row[0, i]) * time_scale + float(off[i]) for i, a in enumerate(arm_ids)}
    depth = None if pred_row.depth is None else {a: float(pred_row.depth[0, i]) for i, a in enumerate(arm_ids)}
    chosen = arm_ids[choice]
    allowed = [a for i, a in enumerate(arm_ids) if mask is None or mask[i]]
    best_q = max(allowed, key=lambda a: q[a])
    fastest = min(allowed, key=lambda a: lat[a])
    if mode.kind == "economy":
        best_q = max(allowed, key=lambda a: q[a])
        reason = (f"the cheapest model whose chance of being right ({q[chosen]:.2f}) is within {mode.margin:.2f} of the "
                  f"best ({best_q}, {q[best_q]:.2f})")
        return RouteExplanation(mode.name, chosen, q, lat, None, reason)
    if mode.kind == "budget":
        budget = mode.budget_s * time_scale
        reason = (f"best predicted quality within the {budget:.1f}s planning budget"
                  if float(lat_row[0, choice]) <= mode.budget_s + 1e-9 else "no model fits the budget, so the fastest one")
    elif chosen == best_q and chosen == fastest:
        reason = "highest predicted quality and also the fastest"
    elif mode.kind == "tradeoff" and mode.time_curve == "scaled":
        fac = {a: float(v) for a, v in zip(arm_ids, time_factor(mode, np.asarray(lat_row, float))[0])}
        reason = (f"highest time-scaled score: {q[chosen]:.2f} x {fac[chosen]:.2f} for speed = {q[chosen] * fac[chosen]:.2f}"
                  + ("" if chosen == best_q else f" (best quality {best_q} {q[best_q]:.2f} x {fac[best_q]:.2f} = "
                     f"{q[best_q] * fac[best_q]:.2f})") + f"; time moves scores by up to +-{mode.scale_x:.0%}")
    elif mode.kind == "tradeoff" and mode.time_curve == "log_ratio":
        idx = [i for i, a in enumerate(arm_ids) if a in allowed]
        sd = slowdown(np.asarray(lat_row, float)[0, idx])
        x = {arm_ids[i]: float(v) for i, v in zip(idx, sd)}
        k = mode.per_doubling
        rate = f"{k:.2f} per doubling of the wait" + (f" + {mode.lam / time_scale:.3f} per second beyond "
                                                      f"{mode.beyond_s * time_scale:.0f}s" if mode.lam > 0 else "")
        if chosen == best_q:
            reason = (f"highest predicted quality ({q[chosen]:.2f}) at {x[chosen]:.1f}x the fastest model's time; "
                      f"worth it: {mode.name} gives up to {rate} in quality")
        elif chosen == fastest:
            reason = (f"fastest; the best model ({best_q}) is {q[best_q] - q[chosen]:+.2f} better but takes "
                      f"{x[best_q]:.1f}x as long, more than {mode.name} pays ({rate})")
        else:
            reason = (f"{x[chosen]:.1f}x the fastest model's time for {q[chosen] - q[fastest]:+.2f} quality; the best "
                      f"({best_q}) adds {q[best_q] - q[chosen]:+.2f} for {x[best_q] / x[chosen]:.1f}x more time, "
                      f"under {mode.name}'s {rate}")
    elif chosen == best_q:
        reason = f"highest predicted quality ({q[chosen]:.2f}), worth the extra time in {mode.name} mode"
    elif chosen == fastest:
        gain = q[best_q] - q[chosen]
        reason = f"fastest; the best model ({best_q}) is only {gain:+.2f} better for {lat[best_q] - lat[chosen]:.1f}s more"
    else:
        reason = f"best quality-for-time trade-off in {mode.name} mode"
    if mode.kind == "depth":
        reason += " (depth-weighted)"
    return RouteExplanation(mode.name, chosen, q, lat, depth, reason)
