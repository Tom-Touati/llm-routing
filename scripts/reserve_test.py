"""Held-out test of the shipped artifact on the locked in-distribution reserve (reports/prereg_reserve_in.md).

  LLMR_PREREG_SHA256=<sha of the committed prereg> python scripts/reserve_test.py [--B 2000]
  -> reports/reserve_test/results.{json,md}

Nothing is refitted: the shipped RoutingSystem and topic routing are loaded from artifacts/router/ and scored on the
2,000 reserve rows (labelled by scripts/label_reserve_in.sh), minus near-duplicates of the 24,879 training questions.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np

from heldout_test import guard
from llm_router.arms import load_pool
from llm_router.build import EMBEDDER
from llm_router.corpus import ARMS
from llm_router.eval import curves as C
from llm_router.eval.ratios import default_tau
from llm_router.eval.standard import report as std_report
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.io_utils import read_jsonl, repo_path
from llm_router.matrix import build_router_data
from llm_router.policy import ModeConfig, arm_mask, decide
from llm_router.system import NoveltyGate, RoutingSystem

PREREG = "reports/prereg_reserve_in.md"
ART = repo_path("artifacts", "router")
OUT = repo_path("reports", "reserve_test")
star = lambda p: "**" if p < 0.01 else "*" if p < 0.05 else ""


def p_two_sided(d: np.ndarray) -> float:
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def loo_remoteness(E: np.ndarray, own: np.ndarray, k: int = 5) -> np.ndarray:
    """Each training question's remoteness against the others (itself left out)."""
    out = np.empty(len(E))
    for s in range(0, len(E), 512):
        S = E[s:s + 512] @ E.T
        S[np.arange(S.shape[0]), s + np.arange(S.shape[0])] = -1
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        sim = np.take_along_axis(S, top, 1).mean(1)
        out[s:s + 512] = (1 - sim) / np.maximum(1e-6, 1 - own[top].mean(1))
    return out


def decision_inputs(system: RoutingSystem, x, mode="balanced"):
    s = system.score(x, mode)
    q = s.q.copy()
    if s.forced is not None:
        rows = s.forced >= 0
        q[rows, s.forced[rows]] = 1e6
    return s, q, s.latency


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    guard(PREREG)
    pool = load_pool(arm_ids=ARMS)
    meta = json.loads((ART / "router.json").read_text())
    data, _ = build_router_data(pool, ARMS, bench=str(repo_path("data", "reserve", "reserve_in.jsonl")),
                                label_dir=str(repo_path("runs", "labels_reserve_in")), quality_source="auto_only",
                                embedder=(EMBEDDER["name"], EMBEDDER["backend"]))
    keep_ids = {l.strip() for l in open(repo_path("data", "reserve", "reserve_in_sample_ids.txt")) if l.strip()}
    data = data.subset(np.flatnonzero([i in keep_ids for i in data.ids]))
    nz = np.load(ART / "novelty.npz")
    ref, own = nz["emb"].astype(np.float32), nz["own"].astype(np.float32)
    maxsim = np.concatenate([(data.emb[s:s + 512] @ ref.T).max(1) for s in range(0, len(data), 512)])
    n_all = len(data)
    t = data.subset(np.flatnonzero(maxsim < 0.95))
    print(f"reserve rows labelled {n_all}, after near-duplicate removal {len(t)}", flush=True)

    shipped = RoutingSystem.load(ART, pool)
    Qz = np.where(np.isfinite(t.Q), t.Q, 0.0)
    singles = C.single_arm_policies(t.Q, t.L, t.arm_ids)
    lo, hi = C.latency_range(singles)
    W = stratified_bootstrap_weights(np.asarray(t.source), B=a.B, seed=0)
    i = np.arange(len(t))

    # systems: shipped, topic routing, the 20% gate variant; no routing = the single models' path; oracle
    loo = loo_remoteness(ref, own, int(meta["remote"].get("k", 5)))
    thr10, thr20 = float(np.quantile(loo, 0.90)), float(np.quantile(loo, 0.80))
    g = shipped.gate
    gate20 = NoveltyGate(ref, own, {**g.cfg, "threshold": thr20}, g.difficulty)
    variant20 = replace(shipped, gate=gate20)
    s_ship, q_ship, l_ship = decision_inputs(shipped, t)
    _, q20, l20 = decision_inputs(variant20, t)
    bp = shipped.basic.predict(t)
    l_topic = shipped.latency(t, bp.tokens)
    paths = {"shipped system": C.sweep_tradeoff("shipped", q_ship, l_ship, t.Q, t.L),
             "gate at 20% of familiar": C.sweep_tradeoff("g20", q20, l20, t.Q, t.L),
             "topic routing": C.sweep_tradeoff("topic", bp.q, l_topic, t.Q, t.L),
             "no routing": singles,
             "oracle": C.sweep_tradeoff("oracle", Qz, t.L, t.Q, t.L)}
    auc = {k: float(C.path_area(*C.path_curve(ps)[:2], lo, hi)) for k, ps in paths.items()}
    boot = {k: np.array([C.path_area(*C.path_curve(ps, w)[:2], lo, hi) for w in W]) for k, ps in paths.items()}

    def diff(a_, b_):
        d = boot[a_] - boot[b_]
        return {"gain": auc[a_] - auc[b_], "ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))], "p": p_two_sided(d)}

    res = {"n_labelled": n_all, "n_test": len(t), "B": a.B, "auc": auc, "latency_range_s": [lo, hi],
           "primary": diff("shipped system", "topic routing"),
           "vs_no_routing": diff("shipped system", "no routing"),
           "gate20_vs_shipped": diff("gate at 20% of familiar", "shipped system"),
           "gate_thresholds": {"shipped": float(g.threshold), "loo_10pct": thr10, "loo_20pct": thr20}}
    p = res["primary"]
    res["decision"] = ("beats topic routing" if p["ci"][0] > 0 else "worse" if p["ci"][1] < 0 else "no detectable difference")

    # balanced mode as shipped (lambda from router.json), with the high-stakes override as the engine applies it
    modes = {k: ModeConfig(**v) for k, v in meta["modes"].items()}
    bmodes = {k: ModeConfig(**v) for k, v in meta["basic_modes"].items()}
    mask = arm_mask(modes["balanced"], t.arm_ids, [pool.arm(x).deep_capable for x in t.arm_ids])
    ch = np.asarray(decide(modes["balanced"], replace(s_ship.pred, q=q_ship), l_ship, mask), int)
    stakes_flag = np.zeros(len(t), bool)
    if shipped.stakes is not None:
        stakes_flag = shipped.stakes.probability(t) >= shipped.stakes.detector.threshold
        if stakes_flag.any():
            sa, qa, la = decision_inputs(shipped, t, "accurate")
            ch_acc = np.asarray(decide(modes["accurate"], replace(sa.pred, q=qa), la, mask), int)
            ch = np.where(stakes_flag, ch_acc, ch)
    chb = np.asarray(decide(bmodes["balanced"], bp, l_topic, mask), int)
    bq, bl, tq, tl = Qz[i, ch], t.L[i, ch], Qz[i, chb], t.L[i, chb]
    dq, dl = W @ (bq - tq) / W.sum(1), W @ (bl - tl) / W.sum(1)
    res["balanced"] = {"shipped": {"quality": float(bq.mean()), "seconds": float(bl.mean())},
                       "topic": {"quality": float(tq.mean()), "seconds": float(tl.mean())},
                       "quality_gain": float(bq.mean() - tq.mean()), "quality_ci": [float(np.quantile(dq, .025)), float(np.quantile(dq, .975))],
                       "quality_p": p_two_sided(dq), "seconds_diff": float(bl.mean() - tl.mean()),
                       "seconds_ci": [float(np.quantile(dl, .025)), float(np.quantile(dl, .975))], "seconds_p": p_two_sided(dl),
                       "usage": {x: float((ch == k).mean()) for k, x in enumerate(t.arm_ids)}}
    res["flags"] = {"unfamiliar_gate": float(s_ship.unfamiliar.mean()), "high_stakes": float(stakes_flag.mean())}

    recs = {r["id"]: r for r in read_jsonl(repo_path("data", "reserve", "reserve_in.jsonl"))}
    tau = default_tau([recs[str(x)]["grader"] for x in t.ids])
    params = [pool.models[pool.arm(x).model].params_b for x in t.arm_ids]
    preds = {"shipped": (q_ship, l_ship), "topic": (bp.q, l_topic), "oracle": (Qz, t.L)}
    res["standard"] = std_report(preds, t.Q, t.L, np.asarray(t.source), params, tau)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    fmt = lambda d: f"{d['gain']:+.4f}{star(d['p'])} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}] (p = {d['p']:.3f})"
    b = res["balanced"]
    L = ["# The shipped artifact on the in-distribution reserve (held-out test)", "",
         f"Pre-registered in {PREREG}. {n_all:,} reserve questions labelled, {len(t):,} after removing near-duplicates of the "
         f"24,879 training questions. Nothing refitted. Paired bootstrap stratified by source, B = {a.B}; * p < 0.05, ** p < 0.01.", "",
         f"**Primary (shipped system vs topic routing, path AUC): {fmt(res['primary'])} -> {res['decision']}.**", "",
         "| system | path AUC |", "|---|---|"] + [f"| {k} | {v:.4f} |" for k, v in auc.items()] + [
         "", f"- vs no routing: {fmt(res['vs_no_routing'])}",
         f"- unfamiliar-question gate at 20% of familiar instead of 10% (thresholds from leave-one-out remoteness of the "
         f"training questions: {thr20:.2f} vs {thr10:.2f}; shipped {g.threshold:.2f}): {fmt(res['gate20_vs_shipped'])}",
         f"- balanced mode as shipped: {b['shipped']['quality']:.3f} right at {b['shipped']['seconds']:.1f} s vs topic routing "
         f"{b['topic']['quality']:.3f} at {b['topic']['seconds']:.1f} s; quality {b['quality_gain']:+.3f}{star(b['quality_p'])} "
         f"[{b['quality_ci'][0]:+.3f}, {b['quality_ci'][1]:+.3f}], seconds {b['seconds_diff']:+.1f}{star(b['seconds_p'])} "
         f"[{b['seconds_ci'][0]:+.1f}, {b['seconds_ci'][1]:+.1f}]",
         f"- flagged: unfamiliar-question gate {res['flags']['unfamiliar_gate']:.1%}, high-stakes gate {res['flags']['high_stakes']:.1%}",
         "- balanced-mode model usage: " + ", ".join(f"{k} {v:.0%}" for k, v in b["usage"].items())]
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
