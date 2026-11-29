"""Generate and grade answers for every (prompt, arm) pair. Resumable and append-only.

Output: runs/labels/<arm_id>.jsonl, one record per prompt:
  prompt_id, arm, text, prompt_tokens, completion_tokens, gpu_latency_s, finish_reason,
  mean_logprob, min_logprob, score, grade_details, ts

Usage (research box, llama-server already serving the arm's model on --url):
  python -m llm_router.labelling.run_generation --arm qwen3.5-2b --url http://127.0.0.1:8081 \
      --bench data/benchmark.jsonl --workers 16 [--limit 200] [--ids-file pilot_ids.txt]
"""
from __future__ import annotations

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..arms import load_pool
from ..backends import ServerBackend
from ..data.graders import grade
from ..io_utils import append_jsonl, done_keys, read_jsonl, repo_path


def messages_for(rec: dict) -> list[dict]:
    msgs = []
    if rec.get("system"):
        msgs.append({"role": "system", "content": rec["system"]})
    for shot in rec.get("shots") or []:   # retrieved worked examples (few-shot), as earlier turns
        msgs += [{"role": "user", "content": shot["user"]}, {"role": "assistant", "content": shot["answer"]}]
    msgs.append({"role": "user", "content": rec["user"]})
    return msgs


def label_arm(arm_id: str, url: str, bench: str, out_dir: str, workers: int = 16, limit: int | None = None,
              ids: set[str] | None = None, retries: int = 3) -> int:
    pool = load_pool(arm_ids=[arm_id])  # also finds the extra same-size arms
    arm = pool.arm(arm_id)
    out = f"{out_dir}/{arm_id}.jsonl"
    done = {k[0] for k in done_keys(out, ("prompt_id",))}
    if arm.subset_file:
        sub = {l.strip() for l in open(repo_path(arm.subset_file), encoding="utf-8") if l.strip()}
        ids = sub if ids is None else (ids & sub)
    recs = [r for r in read_jsonl(bench) if r["id"] not in done and (ids is None or r["id"] in ids)]
    if limit:
        recs = recs[:limit]
    print(f"[{arm_id}] {len(done)} done, {len(recs)} to go", flush=True)
    backend = ServerBackend(url)
    lock = threading.Lock()
    buf: list[dict] = []
    t0 = time.time()
    n_done = 0

    def work(rec):
        last_err = None
        for attempt in range(retries):
            try:
                g = backend.generate(messages_for(rec), max_tokens=arm.max_tokens, temperature=arm.temperature,
                                     thinking=arm.thinking, logprobs=arm.logprobs)
                gr = grade(rec["grader"], g.text, rec["gold"])
                return {"prompt_id": rec["id"], "arm": arm_id, "text": g.text, "reasoning": g.extras.get("reasoning", ""),
                        "prompt_tokens": g.prompt_tokens, "completion_tokens": g.completion_tokens,
                        "gpu_latency_s": round(g.latency_s, 3), "finish_reason": g.finish_reason,
                        "mean_logprob": g.mean_logprob, "min_logprob": g.min_logprob,
                        "score": gr.score, "grade_details": gr.details, "ts": time.time()}
            except Exception as e:  # server hiccup: back off and retry
                last_err = e
                time.sleep(2 * (attempt + 1))
        print(f"[{arm_id}] FAILED {rec['id']}: {last_err!r}", flush=True)
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, r) for r in recs]
        for f in as_completed(futs):
            res = f.result()
            if res is None:
                continue
            with lock:
                buf.append(res)
                n_done += 1
                if len(buf) >= 20:
                    append_jsonl(out, buf)
                    buf.clear()
                if n_done % 200 == 0:
                    rate = n_done / (time.time() - t0)
                    print(f"[{arm_id}] {n_done}/{len(recs)}  {rate:.2f} prompts/s", flush=True)
    if buf:
        append_jsonl(out, buf)
    print(f"[{arm_id}] finished {n_done} in {time.time() - t0:.0f}s", flush=True)
    return n_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--bench", default=str(repo_path("data", "benchmark.jsonl")))
    ap.add_argument("--out-dir", default=str(repo_path("runs", "labels")))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids-file")
    a = ap.parse_args()
    ids = None
    if a.ids_file:
        with open(a.ids_file, encoding="utf-8") as f:
            ids = {line.strip() for line in f if line.strip()}
    label_arm(a.arm, a.url, a.bench, a.out_dir, a.workers, a.limit, ids)


if __name__ == "__main__":
    main()
