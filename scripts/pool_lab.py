"""Gaps 3-4 (docs/gap_analysis.md): which pool of models is worth routing over, and how many labels a new model needs.
Development data: first wave, auto-graded, all 7 arms (5 main + phi-4-mini + llama-3.2-1b). Same folds as cv_lab.

  python scripts/pool_lab.py subsets     -> reports/standard/pool_subsets.{json,md}
  python scripts/pool_lab.py onboarding  -> reports/standard/onboarding.{json,md}

subsets     For every subset of >= 2 arms: oracle, best single arm, and a learnable router (cross-fitted task-type
            table: mean quality and mean log length per dataset from the other folds). AUC over ONE latency range (all
            7 arms), so subsets are comparable; a subset without the cheap arms gets its cheapest quality below its range.
            The learnable router is also run with the full learned router (fine_resid_knn_ridgelen) for the default pool
            and the best few subsets.
onboarding  Pool = 5 main arms + one new arm. The router (fine_resid_knn_ridgelen, tuned on an inner split) sees all
            labels of the old arms and only n labelled prompts of the new arm (n = 0, 25, 50, 100, 200, 500, all);
            test folds are fully labelled. Reports path AUC vs n against the 5-arm router.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import cv_lab  # noqa: E402
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval import curves as C  # noqa: E402
from llm_router.eval.experiment import tune_family  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.policy import predicted_latency  # noqa: E402
from llm_router.routers.residual import residual_specs  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402

MAIN = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]
NEW = ["llama-3.2-1b", "phi-4-mini"]
ALL = MAIN + NEW


def load7():
    pool = load_pool(arm_ids=ALL)
    data, _ = build_router_data(pool, ALL, quality_source="auto_only", embedder=("BAAI/bge-small-en-v1.5", "fastembed"))
    data = replace(data, emb_q=data.emb, D=None)
    groups = cv_lab.dup_groups(data.emb)
    folds = cv_lab.make_folds(data.ids, np.array([f"{u}|{s}" for u, s in zip(data.use_case, data.source)]), groups, 5)
    return pool, data, folds


def auc(q, lat, Q, L, lo, hi):
    x, y, _ = C.path_curve(C.sweep_tradeoff("x", q, lat, Q, L))
    return float(C.path_area(x, y, lo, hi))


BUDGETS = (5.0, 10.0, 15.0, 25.0, 40.0)


def strict(q, lat, Q, L, lo, hi, n=256):
    """AUC over a fixed latency range where a budget below the pool's fastest operating point scores 0 (it cannot be
    met), plus quality at fixed mean-latency budgets (None when the pool cannot meet the budget)."""
    x, y, _ = C.path_curve(C.sweep_tradeoff("x", q, lat, Q, L))
    grid = np.linspace(lo, hi, n)
    vals = np.where(grid < x[0], 0.0, np.interp(grid, x, y, right=y[-1]))
    at = {f"q@{b:g}s": (None if b < x[0] else float(np.interp(b, x, y, right=y[-1]))) for b in BUDGETS}
    return float(vals.mean()), at


def task_table_oof(data, folds, cols):
    """Cross-fitted per-dataset mean quality and mean log length for the given arm columns."""
    Q, T = data.Q[:, cols], np.log1p(data.T[:, cols])
    src = np.asarray(data.source)
    q, t = np.zeros_like(Q), np.zeros_like(T)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        gq, gt = np.nanmean(Q[tr], 0), np.nanmean(T[tr], 0)
        for s in np.unique(src[te]):
            m = tr & (src == s)
            q[te & (src == s)] = np.where(np.isfinite(np.nanmean(Q[m], 0)), np.nanmean(Q[m], 0), gq) if m.any() else gq
            t[te & (src == s)] = np.where(np.isfinite(np.nanmean(T[m], 0)), np.nanmean(T[m], 0), gt) if m.any() else gt
    return q, np.expm1(t)


def subsets():
    pool, data, folds = load7()
    lo, hi = C.latency_range(C.single_arm_policies(data.Q, data.L, data.arm_ids))
    rows = []
    for r in range(2, len(ALL) + 1):
        for sub in itertools.combinations(range(len(ALL)), r):
            cols = list(sub)
            Q, L = data.Q[:, cols], data.L[:, cols]
            Qz = np.where(np.isfinite(Q), Q, 0)
            ids = [data.arm_ids[c] for c in cols]
            qh, th = task_table_oof(data, folds, cols)
            lat = predicted_latency(pool, ids, data.prompt_tokens, th)
            singles = [strict(np.eye(len(cols))[[k] * len(Q)], L, Q, L, lo, hi)[0] for k in range(len(cols))]
            tr_auc, tr_at = strict(qh, lat, Q, L, lo, hi)
            rows.append({"arms": ids, "oracle": strict(Qz, L, Q, L, lo, hi)[0], "best_single": max(singles),
                         "task_router": tr_auc, **{f"router {k}": v for k, v in tr_at.items()}})
    for r in rows:
        r["router_gain_over_single"] = r["task_router"] - r["best_single"]
        r["headroom"] = r["oracle"] - r["best_single"]
    rows.sort(key=lambda r: -r["task_router"])
    out = ROOT / "reports" / "standard"
    (out / "pool_subsets.json").write_text(json.dumps(rows, indent=1))
    L = ["# Which pool is worth routing over? (development, first wave, 7 arms)", "",
         "AUC over one latency range for all subsets; a budget a pool cannot meet scores 0. 'task router' = cross-fitted best "
         "model per dataset (learnable). q@Ns = the task router's quality at a mean latency of N seconds ('-' = cannot meet it).", "",
         "| pool | n | best single | task router | router - single | oracle | " + " | ".join(f"q@{b:g}s" for b in BUDGETS) + " |",
         "|---|---|---|---|---|---|" + "---|" * len(BUDGETS)]
    default = next(r for r in rows if sorted(r["arms"]) == sorted(MAIN))
    fq = lambda v: "-" if v is None else f"{v:.3f}"
    for r in rows[:15] + [default]:
        L.append(f"| {', '.join(r['arms'])}{' (default)' if r is default else ''} | {len(r['arms'])} | {r['best_single']:.4f} | "
                 f"{r['task_router']:.4f} | {r['router_gain_over_single']:+.4f} | {r['oracle']:.4f} | "
                 + " | ".join(fq(r[f'router q@{b:g}s']) for b in BUDGETS) + " |")
    by_n = {}
    for r in rows:
        by_n.setdefault(len(r["arms"]), []).append(r["task_router"])
    L += ["", "Best task-router AUC by pool size: " + ", ".join(f"{k}: {max(v):.4f}" for k, v in sorted(by_n.items()))]
    (out / "pool_subsets.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def onboarding():
    pool, data, folds = load7()
    spec = {s.family: s for s in residual_specs()}["fine_resid_knn_ridgelen"]
    res = {}
    for new in NEW:
        arms = MAIN + [new]
        d = data.select_arms(arms)
        lo, hi = C.latency_range(C.single_arm_policies(d.Q, d.L, arms))
        base5 = data.select_arms(MAIN)
        curve = {}
        for n in (0, 25, 50, 100, 200, 500, -1):
            q_all, t_all = np.zeros_like(d.Q), np.zeros_like(d.Q)
            for f in np.unique(folds):
                tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
                dtr = d.subset(tr)
                if n >= 0:
                    keep = np.random.default_rng(f).permutation(len(tr))[:n]
                    Qm, Tm = dtr.Q.copy(), dtr.T.copy()
                    mask = np.ones(len(tr), bool)
                    mask[keep] = False
                    Qm[mask, -1], Tm[mask, -1] = np.nan, np.nan
                    if n == 0:   # no label at all: assume the new arm is as good and as long as the average old arm
                        Qm[:, -1] = np.nanmean(Qm[:, :-1], 1)
                        Tm[:, -1] = np.nanmean(Tm[:, :-1], 1)
                    dtr = replace(dtr, Q=Qm, T=Tm)
                inner = split_assign(dtr.ids, dtr.use_case, seed=14 + f, frac=(0.82, 0.18, 0.0))
                itr, iva = dtr.subset(np.flatnonzero(inner == "train")), dtr.subset(np.flatnonzero(inner == "val"))
                full_va = d.subset(tr).subset(np.flatnonzero(inner == "val"))
                r = tune_family(spec, itr, replace(iva, Q=full_va.Q, T=full_va.T, L=full_va.L), pool).router.fit(dtr)
                p = r.predict(d.subset(te))
                q_all[te], t_all[te] = p.q, p.tokens
            lat = predicted_latency(pool, arms, d.prompt_tokens, t_all)
            curve["all" if n < 0 else n] = auc(q_all, lat, d.Q, d.L, lo, hi)
            print(new, n, curve["all" if n < 0 else n], flush=True)
        q5 = np.zeros_like(base5.Q)
        t5 = np.zeros_like(base5.Q)
        for f in np.unique(folds):
            tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            dtr = base5.subset(tr)
            inner = split_assign(dtr.ids, dtr.use_case, seed=14 + f, frac=(0.82, 0.18, 0.0))
            r = tune_family(spec, dtr.subset(np.flatnonzero(inner == "train")), dtr.subset(np.flatnonzero(inner == "val")), pool).router.fit(dtr)
            p = r.predict(base5.subset(te))
            q5[te], t5[te] = p.q, p.tokens
        # 5-arm router scored on the 6-arm latency range for comparability
        lat5 = predicted_latency(pool, MAIN, base5.prompt_tokens, t5)
        res[new] = {"curve": curve, "five_arm_router": auc(q5, lat5, base5.Q, base5.L, lo, hi),
                    "oracle_6": auc(np.where(np.isfinite(d.Q), d.Q, 0), d.L, d.Q, d.L, lo, hi)}
    out = ROOT / "reports" / "standard"
    (out / "onboarding.json").write_text(json.dumps(res, indent=1, default=str))
    L = ["# Onboarding a new model: routing quality vs labelled prompts for the newcomer (development)", "",
         "| new model | 5-arm router | " + " | ".join(f"n={k}" for k in res[NEW[0]]["curve"]) + " | 6-arm oracle |",
         "|---|---|" + "---|" * len(res[NEW[0]]["curve"]) + "---|"]
    for new, v in res.items():
        L.append(f"| {new} | {v['five_arm_router']:.4f} | " + " | ".join(f"{x:.4f}" for x in v["curve"].values()) + f" | {v['oracle_6']:.4f} |")
    (out / "onboarding.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["subsets", "onboarding"])
    ap.add_argument("--new", nargs="*", help="restrict the new arms (default: both)")
    a = ap.parse_args()
    if a.new:
        NEW[:] = a.new
        ALL[:] = MAIN + NEW
    subsets() if a.what == "subsets" else onboarding()
