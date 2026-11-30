"""Quick check of the user's "scale the accuracy score by time" idea on the artifact's validation predictions.

  python scripts/scaled_quick.py   -> reports/balanced_tradeoff/scaled_quick.md

score = q x (1 + X (s - mean s)), s = time score = clip(1 - log2(slowdown vs the fastest model) / 3, 0, 1)
(1 = fastest, 0 = 8x slower or more), centred on the mean over the allowed models for that question. X = how far time
can move a model's score, in percent of its accuracy score. Compared with the old per-second rule (q - 0.0173 s) on the
same validation questions; no hallucination penalty in any row. Validation only: a quick screen, not a selection on
held-out data.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from llm_router.arms import load_pool
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.io_utils import repo_path
from llm_router.policy import ModeConfig, Prediction, arm_mask, decide, predicted_latency, slowdown

GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]


def main():
    art = Path(os.environ.get("LLMR_ARTIFACT_DIR", repo_path("artifacts", "router")))
    z = np.load(art / "calib.npz")
    arms = [str(a) for a in z["arm_ids"]]
    pool = load_pool(arm_ids=arms)
    pred = Prediction(q=z["q_hat"].astype(float), tokens=z["tok_hat"].astype(float))
    pt, Q, T = z["prompt_tokens"].astype(float), np.nan_to_num(z["Q"].astype(float)), z["T"].astype(float)
    lat_hat = predicted_latency(pool, arms, pt, pred.tokens)
    lat_real = predicted_latency(pool, arms, pt, np.where(np.isfinite(T), T, pred.tokens))
    mask = arm_mask(ModeConfig("x", "tradeoff"), arms, [pool.arm(a).deep_capable for a in arms])
    rows = np.arange(len(Q))
    q = np.where(mask[None, :], pred.q, -np.inf)
    s = np.clip(1 - np.log2(slowdown(np.where(mask[None, :], lat_hat, np.inf))) / 3, 0, 1)
    s = np.where(mask[None, :], s, np.nan)
    sbar = np.nanmean(s, axis=1, keepdims=True)
    choices = {"old per-second rule (lam 0.0173)": np.asarray(decide(ModeConfig("b", "tradeoff", lam=0.0172824), pred, lat_hat, mask), int)}
    for X in GRID:
        sc = np.where(mask[None, :], q * (1 + X * (np.nan_to_num(s) - sbar)), -np.inf) - 1e-9 * lat_hat
        choices[f"scaled X = {X:.0%}"] = np.argmax(sc, axis=1)
    W = stratified_bootstrap_weights(np.zeros(len(Q)), B=1000, seed=0)
    base = Q[rows, choices["old per-second rule (lam 0.0173)"]]
    short = {"qwen3-0.6b": "0.6B", "qwen3-1.7b": "1.7B", "qwen3-4b": "4B", "qwen2.5-coder-1.5b": "coder", "granite-4.2-3b": "granite"}
    L = ["# Scaling the accuracy score by time: quick validation check", "",
         f"n = {len(Q):,} validation questions (shipped artifact's calib.npz). score = q x (1 + X (time score - mean)); "
         "time score = 1 - log2(slowdown)/3, clipped to [0, 1]. Differences vs the old per-second rule, paired bootstrap; "
         "* p < 0.05, ** p < 0.01. No hallucination penalty in any row. Validation only (quick screen).", "",
         "User's demo case (+0.10 quality for 11.8 s -> 31.4 s; 0.6B 0.37 @ 3.8 s, coder 0.45 @ 6.6 s, 1.7B 0.51, 4B 0.61, "
         "granite 0.54 @ 38.4 s): the 4B stays ahead up to about X = 35%; from X = 40% the 1.7B or the coder wins.", "",
         "| rule | quality | vs old | mean s | p90 s | " + " | ".join(short[a] for i, a in enumerate(arms) if mask[i]) + " |",
         "|---|---|---|---|---|" + "---|" * int(mask.sum())]
    res = {}
    for name, ch in choices.items():
        qq, t = Q[rows, ch], lat_real[rows, ch]
        d = (W @ (qq - base)) / W.sum(1)
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        star = "**" if p < 0.01 else "*" if p < 0.05 else ""
        mix = {a: float((ch == i).mean()) for i, a in enumerate(arms)}
        res[name] = {"quality": float(qq.mean()), "d_quality": float((qq - base).mean()), "p": p,
                     "seconds": float(t.mean()), "p90": float(np.quantile(t, .9)), "mix": mix}
        dq = "" if name.startswith("old") else f"{(qq - base).mean():+.3f}{star}"
        L.append(f"| {name} | {qq.mean():.3f} | {dq} | {t.mean():.1f} | {np.quantile(t, .9):.1f} | " +
                 " | ".join(f"{mix[a]:.0%}" for i, a in enumerate(arms) if mask[i]) + " |")
    out = repo_path("reports", "balanced_tradeoff")
    out.mkdir(parents=True, exist_ok=True)
    (out / "scaled_quick.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "scaled_quick.json").write_text(json.dumps(res, indent=2))
    print("\n".join(L))


if __name__ == "__main__":
    main()
