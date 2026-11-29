"""Standard (literature) metrics for development CV results: LLMRouterBench, RouteLLM, RouterBench conventions,
plus recall by how many models solve each question, micro vs macro averaging.

  python scripts/standard_report.py [--tags qa_dev spaces]   -> reports/standard/dev.{json,md}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import cv_lab  # noqa: E402
from llm_router.eval.ratios import default_tau  # noqa: E402
from llm_router.eval.standard import report  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402

KEEP = ["no_routing", "topic_trained", "topic_trained_knnlen", "topic_trained_ridgelen", "fine_topic", "fine_resid_knn",
        "fine_resid_knn_ridgelen", "success_add_asym", "success_concat_asym", "qa_resid_aw1_nodens"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["qa_dev", "spaces"])
    a = ap.parse_args()
    pool, data = cv_lab.load("auto_only")
    preds = {}
    for t in a.tags:
        f = ROOT / "reports" / "cv" / t / "oof.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=False)
        assert (z["ids"] == data.ids).all()
        for k in z.files:
            if k.endswith("__q") and k[:-3] in KEEP and k[:-3] not in preds:
                preds[k[:-3]] = (z[k], z[k[:-3] + "__lat"])
    Qz = np.where(np.isfinite(data.Q), data.Q, 0.0)
    preds["oracle"] = (Qz, data.L)
    params = [pool.models[pool.arm(x).model].params_b for x in data.arm_ids]
    graders = {r["id"]: r["grader"] for r in read_jsonl(ROOT / "data" / "benchmark.jsonl")}
    tau = default_tau([graders[i] for i in data.ids])
    res = report(preds, data.Q, data.L, np.asarray(data.source), params, tau)
    res["arms"] = list(data.arm_ids)
    out = ROOT / "reports" / "standard"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev.json").write_text(json.dumps(res, indent=1, default=float))
    arms = res["arms"]
    rf = res["references"]
    L = ["# Standard metrics (development CV, first wave, out-of-fold)", "",
         f"Macro = mean over the {len(set(data.source))} datasets (LLMRouterBench); best single = {arms[rf['best']]}, "
         f"weak = {arms[rf['cheap']]}, strong = {arms[rf['heavy']]} (RouteLLM, generalised to a pool with latency as cost).", "",
         "| router | AvgAcc (macro) | Gain@Best | Gain@Random | Gap@Oracle | CostSave vs best single | APGR | CPT(50%) | CPT(80%) | AIQ | path AUC |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v, p="{:+.1%}": "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else p.format(v)
    for name in list(preds):
        r = res[name]
        L.append(f"| {name} | {r['AvgAcc']:.3f} | {fmt(r['Gain@Best'])} | {fmt(r['Gain@Random'])} | {fmt(r['Gap@Oracle'], '{:.1%}')} | "
                 f"{fmt(r['CostSave'], '{:.1%}')} | {r['APGR']:.3f} | {fmt(r['CPT(50%)'], '{:.2f}')} | {fmt(r['CPT(80%)'], '{:.2f}')} | "
                 f"{r['AIQ']:.4f} | {r['path_AUC']:.4f} |")
    r0 = res[list(preds)[0]]
    L += ["", f"References: AvgAcc best single {r0['AvgAcc_best_single']:.3f}, random {r0['AvgAcc_random']:.3f}, oracle {r0['AvgAcc_oracle']:.3f}.", "",
          "## Recall by how many models solve the question (at the best single model's latency)", "",
          "| router | " + " | ".join(f"{k} solve" for k in range(len(arms) + 1)) + " |", "|---|" + "---|" * (len(arms) + 1)]
    share = res["best_single_recall"]
    L.append("| share of questions | " + " | ".join(f"{share[k]['share']:.1%}" for k in range(len(arms) + 1)) + " |")
    L.append("| best single | " + " | ".join(fmt(share[k]["solved"], "{:.0%}") for k in range(len(arms) + 1)) + " |")
    for name in preds:
        rr = res[name]["recall_by_solvers@best_single_latency"]
        L.append(f"| {name} | " + " | ".join(fmt(rr[k]["solved"], "{:.0%}") for k in range(len(arms) + 1)) + " |")
    (out / "dev.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
