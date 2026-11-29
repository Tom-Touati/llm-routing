"""Build the second labelling wave: new auto-graded prompts plus a pre-declared fresh test split.

The first wave (data/main_ids.txt, 3,426 prompts) is untouched. This writes
  data/benchmark_more.jsonl   new prompts only (never in the first wave), auto-graded sources only
                              (no judge needed), ordered round-robin across sources by a stable hash,
                              so the first N rows are a balanced sample for any N
  data/more_split.json        id -> "train" | "fresh_test", decided by a hash of the id alone
                              (seed 31, 50/50 within each source), before any label exists
  data/more_ids_<N>.txt       the first N ids (what label_all.sh labels; N set from measured throughput)

Labels for this wave go to runs/labels_more/ (LLMR_LABEL_DIR), so every earlier result, split and
pre-registration stays reproducible.

  python scripts/build_more.py --scale 6 --n 4000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

AUTO_SOURCES = ["arc_challenge", "banking77", "bfcl_v3_ast", "finqa", "gretel_text_to_sql", "gsm8k", "hotpotqa_distractor",
                "ifeval", "liquid_structured_extraction", "mbpp", "mmlu", "squad_v1", "squad_v2", "triviaqa_nocontext",
                "wikitablequestions", "xlam_function_calling"]


def h(seed, x):
    return hashlib.sha1(f"{seed}:{x}".encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=6.0)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--pool", help="prebuilt jsonl from build_benchmark (skips rebuilding)")
    a = ap.parse_args()
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from llm_router.data.build_benchmark import build
    from llm_router.io_utils import read_jsonl, write_jsonl

    if a.pool:
        recs = list(read_jsonl(a.pool))
    else:
        tmp = ROOT / "data" / "cache" / "bench_pool.jsonl"
        recs = build(str(tmp), a.scale, AUTO_SOURCES)
    first = {l.strip() for l in open(ROOT / "data" / "main_ids.txt", encoding="utf-8") if l.strip()}
    recs = [r for r in recs if r["id"] not in first and r["source"] in AUTO_SOURCES]
    by_src = defaultdict(list)
    for r in recs:
        by_src[r["source"]].append(r)
    for s in by_src:
        by_src[s].sort(key=lambda r: h(37, r["id"]))
    # round-robin, weighted by availability so big sources are not starved but small ones are not exhausted first
    order, ptr = [], {s: 0 for s in by_src}
    total = sum(len(v) for v in by_src.values())
    credit = {s: 0.0 for s in by_src}
    while len(order) < total:
        for s in sorted(by_src):
            credit[s] += len(by_src[s]) / total
            while credit[s] >= 1 / len(by_src) and ptr[s] < len(by_src[s]):
                order.append(by_src[s][ptr[s]])
                ptr[s] += 1
                credit[s] -= 1 / len(by_src)
        if all(ptr[s] >= len(by_src[s]) for s in by_src):
            break
    split = {}
    for s, rs in by_src.items():
        ranked = sorted(rs, key=lambda r: h(31, r["id"]))
        for j, r in enumerate(ranked):
            split[r["id"]] = "fresh_test" if j % 2 == 0 else "train"
    write_jsonl(ROOT / "data" / "benchmark_more.jsonl", order)
    (ROOT / "data" / "more_split.json").write_text(json.dumps(split, indent=0, sort_keys=True))
    ids = [r["id"] for r in order[: a.n]]
    (ROOT / "data" / f"more_ids_{a.n}.txt").write_text("\n".join(ids) + "\n")
    c = Counter(r["source"] for r in order[: a.n])
    print(f"{len(order)} new prompts; first {a.n}: {dict(sorted(c.items()))}")
    print("fresh_test share in first N:", sum(split[i] == "fresh_test" for i in ids) / len(ids))


if __name__ == "__main__":
    main()
