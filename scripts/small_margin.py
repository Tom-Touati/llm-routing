"""A stricter threshold for the smallest models: subtract a margin from their predicted quality.

  python scripts/small_margin.py   -> reports/small_margin/results.{json,md}

Motivation (error analysis): when the router downgrades to a small model, the downgrade is harmful on 13-23% of the
swaps (the small model fails where the bigger one would have succeeded). A margin d means a small model is chosen
only when its predicted quality beats the alternatives by d more than before.

Variants: margin on Qwen3-0.6B only; margin on every model under 2B (0.6B, Qwen2.5-Coder-1.5B, Qwen3-1.7B).
The margin is CHOSEN ON VALIDATION (inner split of the training data, the fresh-test protocol), then reported on the
fresh test (1,584 questions; post-hoc on an already-opened test, so it is labelled exploratory):
  - path AUC (average quality over speed budgets) vs no margin, paired bootstrap CI
  - per shipped mode: quality, seconds, share within fast mode's 11.8 s promise
  - harmful small picks: the chosen small model fails while a bigger allowed model would have succeeded
  - calibration of the 0.6B when chosen: predicted vs realised quality
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval import curves as C  # noqa: E402
from llm_router.eval.experiment import _path_auc, concat_data  # noqa: E402
from llm_router.eval.ratios import default_tau  # noqa: E402
from llm_router.eval.stats import stratified_bootstrap_weights  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency  # noqa: E402
from llm_router.routers.base import QualityRouter  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402

ART = ROOT / "artifacts" / "router"
OUT = ROOT / "reports" / "small_margin"
GRID = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20]


def main():
    meta = json.loads((ART / "router.json").read_text())
    arms = meta["arm_ids"]
    pool = load_pool(arm_ids=arms)
    params = np.array([pool.models[pool.arm(a).model].params_b for a in arms])
    variants = {"0.6B only": (params < 1.0).astype(float), "all under 2B": (params < 2.0).astype(float)}
    e = meta.get("embedder") or pool.embedder
    emb = (e["name"], e["backend"]) if isinstance(e, dict) else tuple(e)
    d1, _ = build_router_data(pool, arms, quality_source="auto_only", embedder=emb)
    d2, _ = build_router_data(pool, arms, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=emb)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    s2 = np.array([split[i] for i in d2.ids])
    train = concat_data(d1, d2.subset(np.flatnonzero(s2 == "train")))
    te = np.flatnonzero(s2 == "fresh_test")
    X = d2.emb[te]
    dup = np.zeros(len(X), dtype=bool)
    for s in range(0, len(X), 1024):
        dup[s:s + 1024] = (X[s:s + 1024] @ train.emb.T).max(1) >= 0.95
    test = d2.subset(te[~dup])
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    tr, va = train.subset(np.flatnonzero(inner == "train")), train.subset(np.flatnonzero(inner == "val"))
    proto = QualityRouter.load(ART / "router.pkl")

    def curve_auc(r, data, pen):
        pred = r.predict(data)
        lat = predicted_latency(pool, arms, data.prompt_tokens, pred.tokens)
        ps = C.sweep_tradeoff("r", pred.q - pen[None, :], lat, data.Q, data.L, C.LAM_GRID)
        lo, hi = C.latency_range(C.single_arm_policies(data.Q, data.L, arms))
        return ps, lo, hi, pred, lat

    # 1. choose the margin on validation
    rv = proto.clone().fit(tr)
    val = {}
    for vname, vec in variants.items():
        val[vname] = {}
        for d in GRID:
            ps, lo, hi, _, _ = curve_auc(rv, va, d * vec)
            val[vname][d] = float(_path_auc(ps, lo, hi))
    chosen = {v: max(GRID, key=lambda d: (val[v][d], -d)) for v in variants}

    # 2. report on the fresh test
    rt = proto.clone().fit(train)
    graders = {}
    for p in ("benchmark.jsonl", "benchmark_more.jsonl"):
        graders.update({r["id"]: r["grader"] for r in read_jsonl(ROOT / "data" / p)})
    tau = default_tau([graders[i] for i in test.ids])
    Q = np.where(np.isfinite(test.Q), test.Q, 0.0)
    ok = Q >= tau[:, None]
    L = test.L
    n, i = len(test), np.arange(len(test))
    W = stratified_bootstrap_weights(test.use_case, B=1000, seed=0)
    ps0, lo, hi, pred, lat = curve_auc(rt, test, np.zeros(len(arms)))
    deep_capable = [pool.arm(a).deep_capable for a in arms]
    res = {"validation_auc": val, "chosen_margin": chosen, "test": {}}

    def mode_stats(pen):
        out = {}
        for mode in ("fast", "balanced", "accurate"):
            cfg = ModeConfig(**meta["modes"][mode])
            mask = arm_mask(cfg, arms, deep_capable)
            pq = type(pred)(q=pred.q - pen[None, :], tokens=pred.tokens, q_std=pred.q_std, depth=pred.depth)
            c = np.asarray(decide(cfg, pq, lat, mask), int)
            small = params[c] < 2.0
            bigger_ok = np.array([bool((ok[j] & (params > params[c[j]]) & np.asarray(mask, bool)).any()) for j in range(n)])
            harmful = small & ~ok[i, c] & bigger_ok
            st = {"quality": float(Q[i, c].mean()), "latency_s": float(L[i, c].mean()),
                  "small_share": float(small.mean()), "harmful_small_share": float(harmful.mean()),
                  "harmful_of_small_picks": float(harmful.sum() / max(1, small.sum())),
                  "share_0.6b": float((c == arms.index("qwen3-0.6b")).mean())}
            if cfg.kind == "budget":
                st["within_11.8s"] = float((L[i, c] <= 11.81).mean())
            k06 = arms.index("qwen3-0.6b")
            m06 = c == k06
            if m06.any():
                st["0.6b_predicted_vs_realised"] = [float(pred.q[m06, k06].mean()), float(Q[m06, k06].mean())]
            out[mode] = st
        return out

    res["test"]["no margin"] = {"auc": float(_path_auc(ps0, lo, hi)), "modes": mode_stats(np.zeros(len(arms)))}
    for vname, vec in variants.items():
        for d in sorted({chosen[vname], 0.05, 0.10}):
            if d == 0:
                continue
            ps, _, _, _, _ = curve_auc(rt, test, d * vec)
            a1 = float(_path_auc(ps, lo, hi))
            boots = [_path_auc(ps, lo, hi, w) - _path_auc(ps0, lo, hi, w) for w in W]
            res["test"][f"{vname}, margin {d:.2f}" + (" (chosen on validation)" if d == chosen[vname] else "")] = {
                "auc": a1, "gain": a1 - res["test"]["no margin"]["auc"],
                "gain_ci": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                "modes": mode_stats(d * vec)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    md = ["# A stricter threshold for the smallest models (fresh test, exploratory)", "",
          "Margin d subtracted from the predicted quality of the small models; d chosen on validation (inner split of "
          "the training data), reported on the 1,584 fresh-test questions. See the docstring of scripts/small_margin.py.", "",
          "Validation AUC by margin: " + "; ".join(f"{v}: " + ", ".join(f"{d:.2f}→{a:.4f}" for d, a in val[v].items()) for v in variants), "",
          "| router | AUC (all speeds) | gain vs no margin (95% CI) | fast: quality · s · in 11.8 s · harmful small picks | "
          "balanced: quality · s · harmful small picks | accurate: quality · s |", "|---|---|---|---|---|---|"]
    for name, r in res["test"].items():
        f, b, a = r["modes"]["fast"], r["modes"]["balanced"], r["modes"]["accurate"]
        g = f"{r['gain']:+.4f} [{r['gain_ci'][0]:+.4f}, {r['gain_ci'][1]:+.4f}]" if "gain" in r else ""
        md.append(f"| {name} | {r['auc']:.4f} | {g} | {f['quality']:.3f} · {f['latency_s']:.1f} · {f['within_11.8s']:.0%} · "
                  f"{f['harmful_small_share']:.1%} | {b['quality']:.3f} · {b['latency_s']:.1f} · {b['harmful_small_share']:.1%} | "
                  f"{a['quality']:.3f} · {a['latency_s']:.1f} |")
    m = res["test"]["no margin"]["modes"]
    md += ["", "Calibration of Qwen3-0.6B when the router chose it (no margin), predicted vs realised quality: " +
           "; ".join(f"{k}: {v['0.6b_predicted_vs_realised'][0]:.2f} vs {v['0.6b_predicted_vs_realised'][1]:.2f}"
                     for k, v in m.items() if "0.6b_predicted_vs_realised" in v)]
    (OUT / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
