"""Best-of-3 mode, offline: a local judge picks the best of three models' answers (exploratory).

Input: a triples file, one JSON per line {prompt_id, arms: [a1, a2, a3], wave: "first"|"more"}, normally the
router's top three models per prompt. The judge sees the request (system + user) and the three answers in a
per-prompt shuffled order, never the reference, exactly as it would on a laptop, and replies 1, 2 or 3.

  python scripts/judge_best3.py --triples data/best3_triples.jsonl --url http://127.0.0.1:8090 --judge-id qwen3-4b
Writes runs/judge_best3/<judge_id>.jsonl: {prompt_id, order, choice, choice_arm, raw}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.backends import ServerBackend  # noqa: E402
from llm_router.data.graders import strip_thinking  # noqa: E402
from llm_router.io_utils import append_jsonl, done_keys, read_jsonl  # noqa: E402

SYSTEM = ("You compare answers written by different assistants to the same request. Judge which answer best does what "
          "the request asks: correct, complete, and following every format instruction. Ignore length and style unless "
          "the request asks for them. Reply with only the number of the best answer: 1, 2 or 3.")
MAX_ANSWER_CHARS = 2500


def build(rec: dict, answers: list[str]) -> list[dict]:
    req = (f"[Instructions given to the assistant]\n{rec['system']}\n\n" if rec.get("system") else "") + \
          f"[Request]\n{rec['user'][:7000]}"
    body = "\n\n".join(f"[Answer {k + 1}]\n{a[:MAX_ANSWER_CHARS]}" for k, a in enumerate(answers))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{req}\n\n{body}\n\nWhich answer is best? Reply 1, 2 or 3."}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triples", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--judge-id", default="qwen3-4b")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    recs = {}
    for p in ("benchmark.jsonl", "benchmark_more.jsonl"):
        if (ROOT / "data" / p).exists():
            recs.update({r["id"]: r for r in read_jsonl(ROOT / "data" / p)})
    triples = list(read_jsonl(a.triples))
    arms = sorted({x for t in triples for x in t["arms"]})
    text = {}
    for arm in arms:
        for d in ("labels", "labels_more"):
            f = ROOT / "runs" / d / f"{arm}.jsonl"
            if f.exists():
                for g in read_jsonl(f):
                    text[(g["prompt_id"], arm)] = strip_thinking(g["text"])
    out = ROOT / "runs" / "judge_best3" / f"{a.judge_id}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {k[0] for k in done_keys(out, ("prompt_id",))}
    todo = [t for t in triples if t["prompt_id"] not in done and all((t["prompt_id"], x) in text for x in t["arms"])]
    print(f"[best3] {len(triples)} triples, {len(done)} done, {len(todo)} to go", flush=True)
    be = ServerBackend(a.url)

    def work(t):
        pid = t["prompt_id"]
        h = int(hashlib.sha1(f"best3:{pid}".encode()).hexdigest(), 16)
        perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
        order = [t["arms"][i] for i in perms[h % 6]]
        for attempt in range(3):
            try:
                g = be.generate(build(recs[pid], [text[(pid, x)] for x in order]), max_tokens=8, temperature=0.0,
                                thinking=False, logprobs=False)
                m = re.search(r"[123]", strip_thinking(g.text))
                k = int(m.group(0)) - 1 if m else None
                return {"prompt_id": pid, "order": order, "choice": k, "choice_arm": order[k] if k is not None else None,
                        "raw": g.text[:40], "prompt_tokens": g.prompt_tokens, "ts": time.time()}
            except Exception as e:  # noqa: BLE001
                time.sleep(2 * (attempt + 1))
                err = e
        print(f"[best3] failed {pid}: {err!r}", flush=True)
        return None

    buf, n, t0 = [], 0, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(work, t) for t in todo]):
            r = f.result()
            if r:
                buf.append(r)
                n += 1
            if len(buf) >= 50:
                append_jsonl(out, buf)
                buf.clear()
            if n and n % 500 == 0:
                print(f"[best3] {n}/{len(todo)} {n / (time.time() - t0):.1f}/s", flush=True)
    if buf:
        append_jsonl(out, buf)
    print(f"[best3] done {n}", flush=True)


if __name__ == "__main__":
    main()
