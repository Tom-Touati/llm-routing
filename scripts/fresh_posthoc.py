"""POST-HOC secondaries on the fresh test (not pre-registered; written after reports/fresh_test/results.json was committed).

Question (from the parallel session's development headroom analysis, reports/headroom/): how much of a learned router's
gain over topic routing is answer-length prediction? topic_trained predicts output length with a global per-arm median;
fine_resid_knn and cluster use a kNN length model. The length-matched rivals topic_trained_knnlen / _ridgelen are
topic routing with the same length models, so the gain over them is the quality-prediction part alone.

  python scripts/fresh_posthoc.py [--B 2000]
Writes reports/fresh_test/posthoc_length.{json,md}
"""
from __future__ import annotations

import argparse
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
from llm_router.routers.residual import residual_specs  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402

FAMS = ["no_routing", "topic_trained", "topic_trained_knnlen", "topic_trained_ridgelen", "fine_topic",
        "fine_resid_knn", "fine_resid_knn_ridgelen", "cluster", "fine_resid_ridge"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    assert (ROOT / "reports" / "fresh_test" / "results.json").exists()
    pool = load_pool(arm_ids=FT.MAIN_ARMS)
    d1, d2, s2 = FT.load_all(pool)
    tr2, te2 = np.flatnonzero(s2 == "train"), np.flatnonzero(s2 == "fresh_test")
    train = concat_data(d1, d2.subset(tr2))
    test = d2.subset(te2)
    test = test.subset(np.flatnonzero(~FT.near_dup_to(train.emb, test.emb)))
    specs = {s.family: s for s in default_specs(None, fast=True) + residual_specs()}
    fams = [f for f in FAMS if f in specs]
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    add = lambda d: replace(d, emb_q=d.emb, D=None)
    tr, va = train.subset(np.flatnonzero(inner == "train")), train.subset(np.flatnonzero(inner == "val"))
    out = {"note": "POST-HOC, not pre-registered; written after the pre-registered fresh test was committed",
           "n_train": len(train), "n_test": len(test), "B": a.B, "by_rival": {}}
    for rival in ("topic_trained", "topic_trained_knnlen", "topic_trained_ridgelen"):
        r = run_comparison(add(tr), add(va), add(test), pool, [specs[f] for f in fams], B=a.B, seed=0, ensemble=False, rival=rival)
        m = r.get("main", r)
        out["by_rival"][rival] = {f: {"auc": v["auc"], "gain": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]}
                                  for f, v in m["summary"].items() if f in fams}
        out.setdefault("tuning", {f: t["selected"] for f, t in m["tuning"].items()})
        print(rival, {f: round(v["gain"], 4) for f, v in out["by_rival"][rival].items()}, flush=True)
    dest = ROOT / "reports" / "fresh_test"
    (dest / "posthoc_length.json").write_text(json.dumps(out, indent=1, default=float))
    L = ["# Fresh test, POST-HOC: how much of the gain is answer-length prediction?", "",
         "Not pre-registered. Run after reports/fresh_test/results.json was committed, prompted by the development finding "
         "in reports/headroom/ that topic routing predicts output length with a global per-arm median while the learned "
         "routers use a kNN length model. Same train/test/tuning as the pre-registered run.", "",
         f"Train {len(train)}, fresh test {len(test)}, B={a.B}. Gain in path AUC vs each rival, 95% CI.", "",
         "| family | vs topic_trained (median lengths) | vs topic + kNN lengths | vs topic + ridge lengths |", "|---|---|---|---|"]
    for f in fams:
        cells = []
        for rival in ("topic_trained", "topic_trained_knnlen", "topic_trained_ridgelen"):
            v = out["by_rival"][rival][f]
            cells.append(f"{v['gain']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")
        L.append(f"| {f} | " + " | ".join(cells) + " |")
    (dest / "posthoc_length.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
