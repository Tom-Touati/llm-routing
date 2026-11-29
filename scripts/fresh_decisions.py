"""Per-question decisions on the fresh test (eval_framework input), for routers trained exactly as in fresh_test.py.

Run only after the pre-registered fresh test (reports/fresh_test/results.json) exists: this is descriptive analysis.

  python scripts/fresh_decisions.py --families fine_resid_knn topic_trained cluster fine_topic
Writes reports/eval_framework/decisions/fresh__<family>.jsonl and reports/eval_framework/decisions/fresh_train_ids.txt
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fresh_test as FT  # noqa: E402
from make_decisions import rows_for, shipped_modes  # noqa: E402
from llm_router.eval.experiment import concat_data, default_specs, tune_family  # noqa: E402
from llm_router.io_utils import write_jsonl  # noqa: E402
from llm_router.routers.residual import residual_specs  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402
from llm_router.arms import load_pool  # noqa: E402

OUT = ROOT / "reports" / "eval_framework" / "decisions"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["fine_resid_knn", "topic_trained", "cluster", "fine_topic"])
    a = ap.parse_args()
    assert (ROOT / "reports" / "fresh_test" / "results.json").exists(), "run the pre-registered fresh test first"
    pool = load_pool(arm_ids=FT.MAIN_ARMS)
    d1, d2, s2 = FT.load_all(pool)
    tr2, te2 = np.flatnonzero(s2 == "train"), np.flatnonzero(s2 == "fresh_test")
    train = concat_data(d1, d2.subset(tr2))
    test = d2.subset(te2)
    test = test.subset(np.flatnonzero(~FT.near_dup_to(train.emb, test.emb)))
    add = lambda d: replace(d, emb_q=d.emb, D=None)
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    tr, va = add(train.subset(np.flatnonzero(inner == "train"))), add(train.subset(np.flatnonzero(inner == "val")))
    full, tst = add(train), add(test)
    specs = {s.family: s for s in default_specs(None, fast=True) + residual_specs()}
    modes = shipped_modes(train.arm_ids, pool)
    dens = np.sort(tst.emb @ full.emb.T, axis=1)[:, -10:].mean(1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fresh_train_ids.txt").write_text("\n".join(map(str, train.ids)) + "\n")
    from llm_router.policy import predicted_latency
    for f in a.families:
        t = tune_family(specs[f], tr, va, pool)
        t.router.fit(full)
        p = t.router.predict(tst)
        lat = predicted_latency(pool, tst.arm_ids, tst.prompt_tokens, p.tokens)
        rows = rows_for(tst, p.q, p.tokens, lat, modes, dens, extra={"router": t.router.name})
        write_jsonl(OUT / f"fresh__{f}.jsonl", rows)
        print(f"{f}: {t.router.name}, {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
