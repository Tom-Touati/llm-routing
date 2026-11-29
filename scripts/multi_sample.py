"""Gap 7: label noise. Each arm answers a fixed subset of first-wave questions K more times at temperature 0.7, so each
(question, arm) gets an estimated success RATE instead of one greedy 0/1 draw.

  python scripts/multi_sample.py --arm qwen3-0.6b --url http://127.0.0.1:8090 [--n 600 --k 4]
Subset: the first n auto-graded first-wave prompts in a hash order stratified by source (deterministic; written to
data/multi_ids.txt on first use). Output: runs/labels_multi/<arm>.jsonl {prompt_id, arm, k, score, completion_tokens}.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.arms import load_pool  # noqa: E402
from llm_router.backends import ServerBackend  # noqa: E402
from llm_router.data.graders import grade  # noqa: E402
from llm_router.io_utils import append_jsonl, done_keys, read_jsonl  # noqa: E402
from llm_router.labelling.run_generation import messages_for  # noqa: E402


def subset(n: int) -> list[str]:
    f = ROOT / "data" / "multi_ids.txt"
    if f.exists():
        return [l.strip() for l in open(f) if l.strip()]
    main = {l.strip() for l in open(ROOT / "data" / "main_ids.txt") if l.strip()}
    by = defaultdict(list)
    for r in read_jsonl(ROOT / "data" / "benchmark.jsonl"):
        if r["id"] in main and r["grader"] != "judge_reference":
            by[r["source"]].append(r["id"])
    for s in by:
        by[s].sort(key=lambda i: hashlib.sha1(f"multi:{i}".encode()).hexdigest())
    ids, j = [], 0
    while len(ids) < n:
        for s in sorted(by):
            if j < len(by[s]) and len(ids) < n:
                ids.append(by[s][j])
        j += 1
    f.write_text("\n".join(ids) + "\n")
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    arm = load_pool(arm_ids=[a.arm]).arm(a.arm)
    ids = set(subset(a.n))
    recs = [r for r in read_jsonl(ROOT / "data" / "benchmark.jsonl") if r["id"] in ids]
    out = ROOT / "runs" / "labels_multi" / f"{a.arm}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(p, int(k)) for p, k in done_keys(out, ("prompt_id", "k"))}
    jobs = [(r, k) for r in recs for k in range(a.k) if (r["id"], k) not in done]
    print(f"[multi {a.arm}] {len(jobs)} generations to run", flush=True)
    be = ServerBackend(a.url)

    def work(job):
        r, k = job
        for attempt in range(3):
            try:
                g = be.generate(messages_for(r), max_tokens=arm.max_tokens, temperature=a.temperature, thinking=arm.thinking,
                                logprobs=False, seed=1000 + k)
                return {"prompt_id": r["id"], "arm": a.arm, "k": k, "score": grade(r["grader"], g.text, r["gold"]).score,
                        "completion_tokens": g.completion_tokens, "ts": time.time()}
            except Exception:  # noqa: BLE001
                time.sleep(2 * (attempt + 1))
        return None

    buf, n = [], 0
    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(work, j) for j in jobs]):
            r = f.result()
            if r:
                buf.append(r)
                n += 1
            if len(buf) >= 50:
                append_jsonl(out, buf)
                buf.clear()
    if buf:
        append_jsonl(out, buf)
    print(f"[multi {a.arm}] done {n}", flush=True)


if __name__ == "__main__":
    main()
