"""Quality-vs-latency curves on held-out questions, for the AUC chart (slide 4, dashboard).

  python scripts/heldout_curves.py   -> reports/fresh_test/curves.json

Same protocol as scripts/fresh_test.py (train: wave 1 + wave-2 train; test: the 1,584 fresh questions after
near-duplicate removal; families tuned on the inner validation split and refit on train+val). Saves each router's
curve (mean latency, mean quality per operating point), the single models, the oracle curve, the latency range the
AUC averages over, and each family's AUC: everything measured on the held-out questions only.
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
from llm_router.splits import split_assign  # noqa: E402


def main():
    pool = load_pool(arm_ids=FT.MAIN_ARMS)
    FT.LABEL_DIR = str(ROOT / "runs" / "labels_more")
    d1, d2, s2 = FT.load_all(pool)
    train = concat_data(d1, d2.subset(np.flatnonzero(s2 == "train")))
    test = d2.subset(np.flatnonzero(s2 == "fresh_test"))
    keep = ~FT.near_dup_to(train.emb, test.emb)
    test = test.subset(np.flatnonzero(keep))
    specs = {s.family: s for s in default_specs(None, fast=True)}
    fams = [specs[f] for f in ("no_routing", "topic_trained", "cluster")]
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    tr, va = train.subset(np.flatnonzero(inner == "train")), train.subset(np.flatnonzero(inner == "val"))
    add = lambda d: replace(d, emb_q=d.emb, D=None)
    r = run_comparison(add(tr), add(va), add(test), pool, fams, B=200, seed=0, ensemble=False, rival="topic_trained")
    out = {"n_test": len(test), "latency_range": r["latency_range"], "single_arms": r["single_arms"],
           "curves": r["curves"], "auc": {f: v["auc"] for f, v in r["summary"].items()}, "oracle_auc": r["oracle_auc"],
           "selected": {f: t["selected"] for f, t in r["tuning"].items()}}
    (ROOT / "reports" / "fresh_test").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "fresh_test" / "curves.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "curves"}, indent=1))


if __name__ == "__main__":
    main()
