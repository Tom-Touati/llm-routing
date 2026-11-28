"""End-to-end replay through the real runtime (RouterEngine + local CPU inference).

Takes a stratified sample of test prompts, routes them with the shipped artifact in a given mode,
generates on CPU exactly as the demo does, grades the output with the benchmark grader, and
compares realised quality/latency with what the offline simulation predicted for the same
prompts. Run with the GPU hidden to emulate the laptop:

  CUDA_VISIBLE_DEVICES= taskset -c 0-7 python scripts/replay_e2e.py --n 80 --mode balanced --threads 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.data.graders import grade  # noqa: E402
from llm_router.io_utils import read_jsonl, write_jsonl  # noqa: E402
from llm_router.serve.engine import RouterEngine  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--mode", default="balanced")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    eng = RouterEngine(n_threads=a.threads)
    bench = [r for r in read_jsonl(ROOT / "data" / "benchmark.jsonl") if r["grader"] not in ("judge_reference",)]
    split = split_assign(np.array([r["id"] for r in bench]), np.array([f"{r['use_case']}|{r['source']}" for r in bench]), seed=13)
    test = [r for r, s in zip(bench, split) if s == "test"]
    by_uc: dict[str, list] = {}
    for r in sorted(test, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest()):
        by_uc.setdefault(r["use_case"], []).append(r)
    per = max(1, a.n // len(by_uc))
    sample = [r for rs in by_uc.values() for r in rs[:per]]
    labels = {}
    for arm in eng.arm_ids:
        for g in read_jsonl(ROOT / "runs" / "labels" / f"{arm}.jsonl"):
            labels[(g["prompt_id"], arm)] = g
    rows = []
    for i, r in enumerate(sample):
        rq = eng.route(r["user"], a.mode)
        arm = eng.pool.arm(rq.arm)
        msgs = ([{"role": "system", "content": r["system"]}] if r["system"] else []) + [{"role": "user", "content": r["user"]}]
        be = eng._backend_for(rq.arm)
        t0 = time.time()
        g = be.generate(msgs, max_tokens=arm.max_tokens, temperature=0.0, thinking=arm.thinking)
        wall = time.time() - t0
        sc = grade(r["grader"], g.text, r["gold"]).score
        lab = labels.get((r["id"], rq.arm), {})
        rows.append({"prompt_id": r["id"], "use_case": r["use_case"], "arm": rq.arm, "score_cpu": sc,
                     "score_offline": lab.get("score"), "latency_wall_s": wall,
                     "latency_predicted_s": rq.explanation.latency_s[rq.arm], "route_ms": rq.route_ms,
                     "tokens_cpu": g.completion_tokens, "tokens_offline": lab.get("completion_tokens")})
        print(f"{i + 1}/{len(sample)} {r['use_case']:20s} {rq.arm:20s} score {sc} (offline {lab.get('score')}) "
              f"{wall:.1f}s (pred {rq.explanation.latency_s[rq.arm]:.1f}s)", flush=True)
    out = ROOT / "reports" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"replay_{a.mode}.jsonl", rows)
    sc_cpu = np.array([x["score_cpu"] or 0 for x in rows])
    sc_off = np.array([x["score_offline"] if x["score_offline"] is not None else np.nan for x in rows])
    wall = np.array([x["latency_wall_s"] for x in rows])
    pred = np.array([x["latency_predicted_s"] for x in rows])
    summ = {"n": len(rows), "mode": a.mode, "quality_cpu": float(sc_cpu.mean()), "quality_offline_same_choices": float(np.nanmean(sc_off)),
            "agreement_cpu_vs_offline": float(np.nanmean((sc_cpu >= 0.5) == (sc_off >= 0.5))),
            "latency_wall_mean_s": float(wall.mean()), "latency_pred_mean_s": float(pred.mean()),
            "latency_mape": float(np.mean(np.abs(wall - pred) / np.maximum(wall, 1e-6))),
            "route_ms_p50": float(np.median([x["route_ms"] for x in rows]))}
    (out / f"replay_{a.mode}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
