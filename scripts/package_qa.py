"""Package the answer-space + density router for the demo (after its fresh test).

  python scripts/package_qa.py [--out artifacts/router_qa] [--theta 0.85] [--fewshot-modes economic balanced]

Trains the frozen family (reports/answer_space/frozen.json) on every labelled prompt (first wave + second wave),
fits the economic/balanced/performance modes on an inner validation split, builds the few-shot example store
from training questions with verified answers, and writes router.pkl, basic.pkl (trained topic routing),
examples.npz/jsonl and router.json. Point the CLI at it with --artifact-dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fresh_test as FT  # noqa: E402
from fresh_test_qa import frozen_specs  # noqa: E402
from llm_router.answer_space import AnswerStore, answer_embeddings, load_golden, shot_answer  # noqa: E402
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.experiment import concat_data, tune_family  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.modes_density import fit_modes  # noqa: E402
from llm_router.policy import predicted_latency  # noqa: E402
from llm_router.routers.baselines import TopicRouter  # noqa: E402
from llm_router.serve.examples import ExampleStore  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "router_qa"))
    ap.add_argument("--theta", type=float, default=0.85)
    ap.add_argument("--fewshot-modes", nargs="*", default=["economic", "balanced"])
    a = ap.parse_args()
    t0 = time.time()
    pool = load_pool(arm_ids=FT.MAIN_ARMS)
    d1, d2, _ = FT.load_all(pool)
    data = replace(concat_data(d1, d2), D=None)
    data = replace(data, emb_q=data.emb)
    recs = {r["id"]: r for p in ("benchmark.jsonl", "benchmark_more.jsonl") for r in read_jsonl(ROOT / "data" / p)}
    golden = load_golden()
    E, m = answer_embeddings(list(data.ids), recs, golden=golden)
    AnswerStore.fill(data.ids, E, m)
    fam, spec, _, fz = frozen_specs()
    inner = split_assign(data.ids, data.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    tr, va = data.subset(np.flatnonzero(inner == "train")), data.subset(np.flatnonzero(inner == "val"))
    tuned = tune_family(spec, tr, va, pool)
    r_va = tuned.router.clone().fit(tr)
    c = r_va.components(va)
    lat = predicted_latency(pool, va.arm_ids, va.prompt_tokens, r_va.predict(va).tokens)
    params = [pool.models[pool.arm(x).model].params_b for x in va.arm_ids]
    modes = fit_modes(c["q"], c["sigma"], c["mass"], lat, np.where(np.isfinite(va.Q), va.Q, 0), va.L, list(va.arm_ids), params,
                      econ_ref="qwen3-1.7b", perf_ref="qwen3-4b")
    router = tuned.router.clone().fit(data)
    basic = TopicRouter("trained", smoothing=5.0, C=3.0).fit(data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    router.save(out / "router.pkl")
    basic.save(out / "basic.pkl")
    ex = [(recs[str(i)], shot_answer(recs[str(i)], golden)) for i in data.ids]
    keep = [k for k, (_, s) in enumerate(ex) if s]
    ExampleStore.build([ex[k][0] for k in keep], [ex[k][1] for k in keep], data.emb[keep]).save(out)
    h = hashlib.sha1("".join(sorted(map(str, data.ids))).encode()).hexdigest()[:12]
    meta = {"router_name": tuned.router.name, "family": fam, "arm_ids": list(data.arm_ids),
            "embedder": {"name": "BAAI/bge-small-en-v1.5", "backend": "fastembed"}, "n_train": len(data),
            "density_modes": {k: v.to_dict() for k, v in modes.items()},
            "fewshot": {"theta": a.theta, "modes": a.fewshot_modes, "n_examples": len(keep)},
            "best3_judge": "qwen3-4b", "basic_name": "topic_trained", "data_hash": h, "frozen": fz,
            "built": time.strftime("%Y-%m-%d %H:%M")}
    (out / "router.json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"packaged {fam} ({tuned.router.name}) on {len(data)} prompts, {len(keep)} examples -> {out} "
          f"in {time.time() - t0:.0f}s\nmodes: {json.dumps(meta['density_modes'])}")


if __name__ == "__main__":
    main()
