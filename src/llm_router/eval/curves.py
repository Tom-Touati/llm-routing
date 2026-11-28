"""Quality-latency curves.

A *policy* is any rule that picks one arm per prompt; its outcome is a per-prompt vector of
realised quality and realised latency. A router traced over the trade-off parameter lam gives
a family of policies. Because randomly mixing two policies is always possible, the achievable
frontier of a family is the upper concave envelope of its (mean latency, mean quality) points.
Every family's envelope also includes the single-arm policies, since "always use arm a" is
available to any router; the envelope of single arms alone is the no-routing baseline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAM_GRID = np.r_[0.0, np.geomspace(1e-4, 5.0, 64), 1e3]


@dataclass
class PolicySet:
    name: str
    Qsel: np.ndarray   # (P, n) realised quality per policy per prompt
    Lsel: np.ndarray   # (P, n) realised latency
    labels: list

    def means(self, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if w is None:
            return self.Lsel.mean(1), self.Qsel.mean(1)
        s = w.sum()
        return self.Lsel @ w / s, self.Qsel @ w / s

    def concat(self, other: "PolicySet", name: str | None = None) -> "PolicySet":
        return PolicySet(name or self.name, np.vstack([self.Qsel, other.Qsel]), np.vstack([self.Lsel, other.Lsel]),
                         list(self.labels) + list(other.labels))


def _take(M: np.ndarray, choice: np.ndarray) -> np.ndarray:
    return M[np.arange(len(choice)), choice]


def nan_to_zero(Q: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(Q), Q, 0.0)


def policies_from_choices(name: str, choices: list[np.ndarray], Q: np.ndarray, L: np.ndarray, labels) -> PolicySet:
    Qz = nan_to_zero(Q)
    return PolicySet(name, np.stack([_take(Qz, c) for c in choices]), np.stack([_take(L, c) for c in choices]), list(labels))


def sweep_tradeoff(name: str, q_hat: np.ndarray, lat_hat: np.ndarray, Q: np.ndarray, L: np.ndarray,
                   lams=LAM_GRID, mask: np.ndarray | None = None) -> PolicySet:
    choices = []
    for lam in lams:
        u = q_hat - lam * lat_hat - 1e-9 * lat_hat
        if mask is not None:
            u = np.where(mask[None, :], u, -np.inf)
        choices.append(np.argmax(u, axis=1))
    return policies_from_choices(name, choices, Q, L, [f"lam={l:.3g}" for l in lams])


def single_arm_policies(Q: np.ndarray, L: np.ndarray, arm_ids: list[str]) -> PolicySet:
    n = Q.shape[0]
    choices = [np.full(n, a) for a in range(Q.shape[1])]
    return policies_from_choices("single_arms", choices, Q, L, [f"always:{a}" for a in arm_ids])


def oracle_policies(Q: np.ndarray, L: np.ndarray, lams=LAM_GRID) -> PolicySet:
    return sweep_tradeoff("oracle", nan_to_zero(Q), L, Q, L, lams)


def envelope(lat: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upper concave, non-decreasing envelope. Returns (x, y, vertex policy indices)."""
    order = np.lexsort((-q, lat))
    pts = []
    best = -np.inf
    for i in order:  # keep only points that improve quality as latency grows
        if q[i] > best + 1e-12:
            pts.append(i)
            best = q[i]
    hull: list[int] = []
    for i in pts:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            cross = (lat[b] - lat[a]) * (q[i] - q[a]) - (q[b] - q[a]) * (lat[i] - lat[a])
            if cross >= 0:  # b lies on or below the chord a -> i
                hull.pop()
            else:
                break
        hull.append(i)
    idx = np.asarray(hull)
    return lat[idx], q[idx], idx


def env_value(x: np.ndarray, y: np.ndarray, at) -> np.ndarray:
    """Envelope quality at a latency; below the cheapest policy the target is unreachable (NaN)."""
    return np.interp(at, x, y, left=np.nan, right=y[-1])


def area(x: np.ndarray, y: np.ndarray, lo: float, hi: float, n: int = 256) -> float:
    """Mean envelope quality over latency budgets in [lo, hi] (normalised area under the curve)."""
    grid = np.linspace(lo, hi, n)
    vals = np.interp(grid, x, y, left=y[0], right=y[-1])
    vals = np.where(grid < x[0], np.nan, vals)
    # Budgets below the family's cheapest policy are unreachable; count them as the cheapest
    # single-arm quality would (the caller always includes single arms, so this is rare).
    vals = np.where(np.isnan(vals), y[0], vals)
    return float(vals.mean())


def mixture_at_latency(ps: PolicySet, target: float, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-prompt expected outcomes of the envelope policy whose mean latency equals `target`
    (a random mix of the two envelope vertices around it)."""
    lat, q = ps.means(w)
    x, y, idx = envelope(lat, q)
    if target <= x[0]:
        v1 = v2 = idx[0]
        mix = 0.0
    elif target >= x[-1]:
        v1 = v2 = idx[-1]
        mix = 0.0
    else:
        j = int(np.searchsorted(x, target))
        v1, v2 = idx[j - 1], idx[j]
        mix = (target - x[j - 1]) / (x[j] - x[j - 1])
    qv = (1 - mix) * ps.Qsel[v1] + mix * ps.Qsel[v2]
    lv = (1 - mix) * ps.Lsel[v1] + mix * ps.Lsel[v2]
    return qv, lv, {"v1": ps.labels[v1], "v2": ps.labels[v2], "mix": float(mix)}


# ----------------------------------------------------------------------------- unbiased path curves
# The concave envelope above selects points by their *test* quality, which flatters any family
# with many noisy policies (a shuffled-label router gains ~1.5 points from selection alone on
# synthetic data). For test-set reporting we therefore use the *path*: every lam value is a
# policy fixed before seeing test labels, the curve is the piecewise-linear interpolation of
# those points ordered by latency, and mixing (to hit an exact latency) uses latency only.

def path_curve(ps: PolicySet, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat, q = ps.means(w)
    order = np.lexsort((q * 0, lat))  # sort by latency only (ties keep input order)
    return lat[order], q[order], order


def path_area(x: np.ndarray, y: np.ndarray, lo: float, hi: float, n: int = 256) -> float:
    """Mean quality over latency budgets in [lo, hi]; a budget below the cheapest policy gets that
    policy's quality (it is the closest available operating point), above the most expensive the last."""
    grid = np.linspace(lo, hi, n)
    return float(np.interp(grid, x, y, left=y[0], right=y[-1]).mean())


def path_value(x: np.ndarray, y: np.ndarray, at) -> np.ndarray:
    return np.interp(at, x, y, left=np.nan, right=y[-1])


def path_mixture_at_latency(ps: PolicySet, target: float, w: np.ndarray | None = None):
    """Per-prompt expected outcomes of the random mix of the two path policies whose mean latencies
    bracket `target` (chosen by latency alone)."""
    x, y, order = path_curve(ps, w)
    if target <= x[0]:
        v1 = v2 = order[0]
        mix = 0.0
    elif target >= x[-1]:
        v1 = v2 = order[-1]
        mix = 0.0
    else:
        j = int(np.searchsorted(x, target))
        v1, v2 = order[j - 1], order[j]
        mix = 0.0 if x[j] == x[j - 1] else (target - x[j - 1]) / (x[j] - x[j - 1])
    qv = (1 - mix) * ps.Qsel[v1] + mix * ps.Qsel[v2]
    lv = (1 - mix) * ps.Lsel[v1] + mix * ps.Lsel[v2]
    return qv, lv, {"v1": ps.labels[v1], "v2": ps.labels[v2], "mix": float(mix)}


def latency_range(singles: PolicySet) -> tuple[float, float]:
    lat, _ = singles.means()
    return float(lat.min()), float(lat.max())


def gap_recovered(a_router: float, a_baseline: float, a_oracle: float) -> float:
    denom = a_oracle - a_baseline
    return float("nan") if abs(denom) < 1e-12 else (a_router - a_baseline) / denom
