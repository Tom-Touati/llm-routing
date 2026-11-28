"""Package the shipped router from the frozen selection (artifacts/candidates/<stage>/).

Modes are fitted on the validation split with routers trained on train only; the shipped
routers are then refit on all labelled data (train+val+test, after evaluation is complete).

  python scripts/train_router.py --stage test [--fast-budget-s 6]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.arms import load_pool  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.modes_fit import fit_modes  # noqa: E402
from llm_router.routers.base import QualityRouter  # noqa: E402
from llm_router.splits import near_duplicates, split_assign  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="test")
    ap.add_argument("--fast-budget-s", type=float)
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "router"))
    a = ap.parse_args()
    cand = ROOT / "artifacts" / "candidates" / a.stage
    sel = json.loads((cand / "selection.json").read_text())
    pool = load_pool(arm_ids=sel["arms"])
    data, _ = build_router_data(pool, sel["arms"], judge_id=os.environ.get("LLMR_JUDGE_ID", "gpt-oss-20b"))
    split = split_assign(data.ids, [f"{u}|{s}" for u, s in zip(data.use_case, data.source)], seed=sel["split_seed"])
    keep = ~near_duplicates(data.emb, split, 0.95)
    tr = data.subset(np.flatnonzero((split == "train") & keep))
    va = data.subset(np.flatnonzero((split == "val") & keep))
    ours, basic = QualityRouter.load(cand / "ours.pkl"), QualityRouter.load(cand / "basic.pkl")
    modes, info = fit_modes(ours.clone().fit(tr), va, pool, fast_budget_s=a.fast_budget_s)
    bmodes, _ = fit_modes(basic.clone().fit(tr), va, pool, fast_budget_s=info["fast_budget_s"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shipped = ours.clone().fit(data)
    shipped.save(out / "router.pkl")
    basic.clone().fit(data).save(out / "basic.pkl")
    data_hash = hashlib.sha1("".join(sorted(data.ids)).encode()).hexdigest()[:12]
    meta = {"router_name": shipped.name, "router_family": sel["ours"], "basic_name": basic.name, "basic_family": sel["basic"],
            "arm_ids": data.arm_ids, "n_train": len(data), "data_hash": data_hash,
            "modes": {k: v.to_dict() for k, v in modes.items()}, "basic_modes": {k: v.to_dict() for k, v in bmodes.items()},
            "mode_fit": info, "embedder": pool.embedder}
    (out / "router.json").write_text(json.dumps(meta, indent=2))
    print(f"packaged {shipped.name} on {len(data)} prompts -> {out}")
    for k, v in modes.items():
        print(f"  {k:9s} {v.to_dict()}")


if __name__ == "__main__":
    main()
