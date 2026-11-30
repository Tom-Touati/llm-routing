"""Refit the speed-dependent modes for THIS machine, after `llm-router bench` has measured its CPU speeds.

The router's predicted quality does not depend on the machine, but latency does, and so do two mode settings:
  balanced  the quality-per-second rate at the knee of the quality-latency curve
  fast      the planning budget (a safety factor on predicted latency) that keeps the product promise,
            "90% of answers within 11.8 s", on this machine's real speeds
Both are refitted on a calibration set shipped in the artifact (calib.npz: the router's predictions and the real
outcomes for 1,979 labelled questions it was not trained on), with the same rules as src/llm_router/modes_fit.py.
The promise itself stays in absolute seconds; accurate and deep do not depend on speed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..arms import load_pool
from ..eval import curves as C
from ..policy import ModeConfig, arm_mask, decide
from ..routers.base import Prediction


def _latency(pool, arm_ids, prompt_tokens, tokens):
    out = np.empty_like(tokens, dtype=float)
    for k, a in enumerate(arm_ids):
        out[:, k] = pool.profile_for_arm(a).latency(prompt_tokens, tokens[:, k])
    return out


def recalibrate(art_dir: str | Path, profile_path: str | Path | None = None, target_share: float = 0.9) -> dict:
    art = Path(art_dir)
    calib = art / "calib.npz"
    if not calib.exists():
        return {"skipped": "no calib.npz in the router artifact"}
    meta = json.loads((art / "router.json").read_text())
    z = np.load(calib, allow_pickle=False)
    arms = [str(a) for a in z["arm_ids"]]
    pool = load_pool(arm_ids=arms, profile_path=profile_path) if profile_path else load_pool(arm_ids=arms)
    q_hat, tok_hat, pt = z["q_hat"], z["tok_hat"], z["prompt_tokens"].astype(float)
    Q = np.where(np.isfinite(z["Q"]), z["Q"], 0.0)
    T = np.where(np.isfinite(z["T"]), z["T"], tok_hat)
    lat_hat, L = _latency(pool, arms, pt, tok_hat), _latency(pool, arms, pt, T)
    pred = Prediction(q=q_hat, tokens=tok_hat)
    deep_cap = [pool.arm(a).deep_capable for a in arms]
    mask = arm_mask(ModeConfig("x", "tradeoff"), arms, deep_cap)
    i = np.arange(len(Q))

    # balanced: the knee (largest normalised distance above the chord), as in modes_fit.fit_modes
    pts = []
    for lam in C.LAM_GRID:
        c = np.asarray(decide(ModeConfig("b", "tradeoff", lam=lam), pred, lat_hat, mask), int)
        pts.append((lam, L[i, c].mean(), Q[i, c].mean()))
    pts = np.array(pts)
    ln = (pts[:, 1] - pts[:, 1].min()) / max(np.ptp(pts[:, 1]), 1e-9)
    qn = (pts[:, 2] - pts[:, 2].min()) / max(np.ptp(pts[:, 2]), 1e-9)
    lam_bal = float(pts[int(np.argmax(qn - ln)), 0])

    # fast: keep the promised budget in seconds, refit the safety factor on predicted latency
    fast = meta["modes"]["fast"]
    notes = fast.get("notes", "")
    budget = float(notes.split("product budget ")[1].split("s")[0]) if "product budget" in notes else float(fast["budget_s"])
    best_s, share = 0.4, 0.0
    for s in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        c = np.asarray(decide(ModeConfig("fast", "budget", budget_s=budget * s, lam=1e-3), pred, lat_hat, mask), int)
        share = float((L[i, c] <= budget).mean())
        best_s = s
        if share >= target_share:
            break

    before = {"balanced_lam": meta["modes"]["balanced"]["lam"], "fast_budget_s": meta["modes"]["fast"]["budget_s"]}
    meta.setdefault("modes_as_shipped", {k: dict(v) for k, v in meta["modes"].items()})
    meta["modes"]["balanced"]["lam"] = lam_bal
    meta["modes"]["balanced"]["notes"] = "knee of the calibration curve on this machine's measured speeds"
    meta["modes"]["fast"]["budget_s"] = budget * best_s
    meta["modes"]["fast"]["notes"] = (f"product budget {budget:.2f}s; safety factor {best_s} on predicted latency; "
                                      f"{share:.0%} within budget on this machine's calibration set")
    meta["modes_calibrated_for"] = str(profile_path or "artifacts/cpu_profile.json")
    (art / "router.json").write_text(json.dumps(meta, indent=2))
    return {"before": before, "after": {"balanced_lam": lam_bal, "fast_budget_s": budget * best_s},
            "fast_within_budget": share, "n_calibration": int(len(Q))}
