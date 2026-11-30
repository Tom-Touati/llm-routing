"""Unfamiliar-question fallback: how much to favour Qwen3-4B (heavy_weight x1.0 / x1.05 / x1.15), under the shipped
balanced rule, on the seven never-used datasets.

  python scripts/fallback_weight.py   -> reports/balanced_tradeoff/fallback_weight.{json,md}

The shipped routing system (artifacts/router: trained on every labelled question; the never-used datasets were never
seen) scores each question as the engine does (hallucination penalty, novelty gate, topic + difficulty fallback for
unfamiliar questions); only the gate's heavy_weight changes. Realised quality and reference-CPU seconds of the chosen
models; paired bootstrap by dataset against the shipped x1.15 (* p < 0.05, ** p < 0.01). The no-task and simple-request
gates act in the engine on single messages and are not part of this measurement.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from llm_router.arms import load_pool
from llm_router.build import EMBEDDER
from llm_router.corpus import ARMS, Corpus
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.io_utils import repo_path
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency
from llm_router.system import RoutingSystem

OUT = repo_path("reports", "balanced_tradeoff")
WEIGHTS = [1.0, 1.05, 1.15]


def main():
    art = Path(os.environ.get("LLMR_ARTIFACT_DIR", repo_path("artifacts", "router")))
    meta = json.loads((art / "router.json").read_text())
    pool = load_pool(arm_ids=ARMS)
    system = RoutingSystem.load(art, pool)
    ood = Corpus.reserve_ood(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    cfg = ModeConfig(**meta["modes"]["balanced"])
    mask = arm_mask(cfg, ARMS, [pool.arm(a).deep_capable for a in ARMS])
    Q = np.nan_to_num(np.asarray(ood.Q, float))
    rows = np.arange(len(ood))
    W = stratified_bootstrap_weights(np.asarray(ood.source), B=1000, seed=0)
    res, base = {"n": int(len(ood)), "balanced": meta["modes"]["balanced"], "weights": {}}, None
    for w in reversed(WEIGHTS):                                   # the shipped x1.15 first, as the reference
        system.gate.heavy_weight = w
        s = system.score(ood, "balanced")
        ch = np.asarray(decide(cfg, replace(s.pred, q=s.q), s.latency, mask), int)
        if s.forced is not None:
            ch = np.where(s.forced >= 0, s.forced, ch)
        T = np.asarray(ood.T, float)
        lat = predicted_latency(pool, ARMS, ood.prompt_tokens, np.where(np.isfinite(T), T, s.pred.tokens))
        q, t = Q[rows, ch], lat[rows, ch]
        un = np.asarray(s.unfamiliar, bool)
        r = {"quality": float(q.mean()), "seconds": float(t.mean()), "p90_seconds": float(np.quantile(t, 0.9)),
             "flagged": float(un.mean()), "quality_flagged": float(q[un].mean()) if un.any() else None,
             "mix": {a: float((ch == i).mean()) for i, a in enumerate(ARMS)},
             "mix_flagged": {a: float((ch[un] == i).mean()) for i, a in enumerate(ARMS)} if un.any() else None}
        if base is None:
            base = (q, t)
        else:
            dq = (W @ (q - base[0])) / W.sum(1)
            r.update(d_quality=float((q - base[0]).mean()), d_quality_ci=[float(np.quantile(dq, .025)), float(np.quantile(dq, .975))],
                     p_quality=float(min(1.0, 2 * min((dq <= 0).mean(), (dq >= 0).mean()))), d_seconds=float((t - base[1]).mean()))
        res["weights"][str(w)] = r
        print(w, json.dumps({k: v for k, v in r.items() if "mix" not in k}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fallback_weight.json").write_text(json.dumps(res, indent=2))
    star = lambda p: "**" if p < 0.01 else "*" if p < 0.05 else ""
    L = ["# Unfamiliar-question fallback weight under the shipped balanced rule (never-used datasets)", "",
         f"{res['n']:,} questions from the seven never-used datasets; the shipped routing system (never saw them); only the "
         "Qwen3-4B weight in the unfamiliar-question fallback changes. Paired bootstrap by dataset against the shipped "
         "x1.15 (* p < 0.05, ** p < 0.01).", "",
         "| Qwen3-4B weight | quality | vs x1.15 | mean s | p90 s | flagged unfamiliar | quality on flagged | 4B share on flagged |",
         "|---|---|---|---|---|---|---|---|"]
    for w in WEIGHTS:
        r = res["weights"][str(w)]
        d = f"{r['d_quality']:+.3f}{star(r['p_quality'])} [{r['d_quality_ci'][0]:+.3f}, {r['d_quality_ci'][1]:+.3f}]" if "d_quality" in r else ""
        qf = f"{r['quality_flagged']:.3f}" if r["quality_flagged"] is not None else ""
        f4 = f"{r['mix_flagged']['qwen3-4b']:.0%}" if r["mix_flagged"] else ""
        L.append(f"| x{w:g}{' (shipped)' if w == 1.15 else ''} | {r['quality']:.3f} | {d} | {r['seconds']:.1f} | "
                 f"{r['p90_seconds']:.1f} | {r['flagged']:.0%} | {qf} | {f4} |")
    (OUT / "fallback_weight.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
