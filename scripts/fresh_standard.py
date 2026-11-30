"""Standard and literature metrics on the held-out fresh test (1,584 questions), for the presentation's table.

  python scripts/fresh_standard.py   -> reports/standard/fresh.{json,md}

Protocol of scripts/fresh_test.py (train: wave 1 + wave-2 train; families tuned on the inner validation split and
refit on train+val; test: fresh questions after near-duplicate removal). Metrics from src/llm_router/eval/standard.py:
path AUC (ours), LLMRouterBench (AvgAcc macro, Gain@Best, Gap@Oracle, CostSave), RouteLLM generalised to the pool
with latency as cost (APGR, CPT), RouterBench AIQ, and recall on questions only one model solves.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import fresh_test as FT  # noqa: E402
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.experiment import concat_data, default_specs, run_comparison  # noqa: E402
from llm_router.eval.ratios import default_tau  # noqa: E402
from llm_router.eval.standard import report  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.policy import predicted_latency  # noqa: E402
from llm_router.routers.residual import residual_specs  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402


def main():
    pool = load_pool(arm_ids=FT.MAIN_ARMS)
    FT.LABEL_DIR = str(ROOT / "runs" / "labels_more")
    d1, d2, s2 = FT.load_all(pool)
    train = concat_data(d1, d2.subset(np.flatnonzero(s2 == "train")))
    test = d2.subset(np.flatnonzero(s2 == "fresh_test"))
    test = test.subset(np.flatnonzero(~FT.near_dup_to(train.emb, test.emb)))
    specs = {s.family: s for s in default_specs(None, fast=True) + residual_specs()}
    fams = [specs[f] for f in ("no_routing", "topic_trained", "cluster", "fine_resid_knn")]
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    tr, va = train.subset(np.flatnonzero(inner == "train")), train.subset(np.flatnonzero(inner == "val"))
    add = lambda d: replace(d, emb_q=d.emb, D=None)
    r = run_comparison(add(tr), add(va), add(test), pool, fams, B=200, seed=0, ensemble=False, rival="topic_trained")
    preds = {}
    for t in r["_tuned"]:
        if t.family in ("no_routing", "topic_trained", "cluster", "fine_resid_knn"):
            p = t.router.predict(add(test))
            preds[t.family] = (p.q, predicted_latency(pool, test.arm_ids, test.prompt_tokens, p.tokens))
    preds["oracle"] = (np.where(np.isfinite(test.Q), test.Q, 0.0), test.L)
    params = [pool.models[pool.arm(x).model].params_b for x in test.arm_ids]
    graders = {}
    for p in ("benchmark.jsonl", "benchmark_more.jsonl"):
        graders.update({x["id"]: x["grader"] for x in read_jsonl(ROOT / "data" / p)})
    tau = default_tau([graders[i] for i in test.ids])
    res = report(preds, test.Q, test.L, np.asarray(test.source), params, tau)
    res["arms"] = list(test.arm_ids)
    res["auc_gain_vs_topic"] = {f: {"gain": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]} for f, v in r["summary"].items()}
    out = ROOT / "reports" / "standard"
    out.mkdir(parents=True, exist_ok=True)
    (out / "fresh.json").write_text(json.dumps(res, indent=1, default=float))
    fmt = lambda v, p="{:+.1%}": "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else p.format(v)
    L = [f"# Standard metrics on the held-out fresh test ({len(test)} questions)", "",
         "| router | path AUC (ours) | gain vs topic (95% CI) | AvgAcc (macro) | Gain@Best | Gap@Oracle | CostSave | APGR | CPT(50%) | CPT(80%) | AIQ | recall, 1-solver questions |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in preds:
        x = res[name]
        g = res["auc_gain_vs_topic"].get(name)
        gs = f"{g['gain']:+.4f} [{g['ci'][0]:+.4f}, {g['ci'][1]:+.4f}]" if g else ""
        rr = x.get("recall_by_solvers@best_single_latency") or {}
        rec = (rr.get(1) or rr.get("1") or {}).get("solved")
        L.append(f"| {name} | {x['path_AUC']:.4f} | {gs} | {x['AvgAcc']:.3f} | {fmt(x['Gain@Best'])} | {fmt(x['Gap@Oracle'], '{:.1%}')} | "
                 f"{fmt(x['CostSave'], '{:.1%}')} | {x['APGR']:.3f} | {fmt(x['CPT(50%)'], '{:.2f}')} | {fmt(x['CPT(80%)'], '{:.2f}')} | "
                 f"{x['AIQ']:.4f} | {fmt(rec, '{:.0%}')} |")
    r0 = res[list(preds)[0]]
    L += ["", f"Best single model AvgAcc {r0['AvgAcc_best_single']:.3f}; questions only one model solves: "
          f"{(res['best_single_recall'].get(1) or res['best_single_recall'].get('1'))['share']:.1%}, best single model solves "
          f"{(res['best_single_recall'].get(1) or res['best_single_recall'].get('1'))['solved']:.0%} of them."]
    (out / "fresh.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
