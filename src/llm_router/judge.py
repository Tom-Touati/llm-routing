"""LLM-as-judge for open-ended answers (offline only; larger model on the research GPU).

Rubric, 1-5 each:
  correctness   - factually and logically right; follows the instruction; matches the reference
  completeness  - covers what a thorough expert answer would (this is the `depth` target)
  concision     - no padding or rambling

Validation (reported, not assumed): the same judge is run on auto-graded items, and its
correctness >= 4 is compared to the exact grader (agreement, Cohen's kappa). Two judges from
different families are compared on a shared subset.

Usage:
  python -m llm_router.judge --judge-id gpt-oss-20b --url http://127.0.0.1:8099 \
      --prompts-filter judge_reference --arms all --workers 16
  python -m llm_router.judge ... --prompts-filter depth_subset --n-per-usecase 150
  python -m llm_router.judge ... --prompts-filter validation --n-per-usecase 60
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .backends import ServerBackend
from .data.graders import strip_thinking
from .io_utils import append_jsonl, done_keys, read_jsonl, repo_path

JUDGE_SYSTEM = """You are a strict, fair grader of AI assistant answers. Score the RESPONSE to the USER REQUEST on three 1-5 scales:
- correctness: 5 = fully correct and follows every instruction; 3 = partly correct or partly follows instructions; 1 = wrong, off-task or empty. If a REFERENCE is given, judge agreement with its content (wording may differ).
- completeness: 5 = covers everything a thorough expert answer would; 3 = covers the main point but misses important parts; 1 = superficial or missing most content.
- concision: 5 = no padding; 1 = mostly filler or repetition.
Judge only the response's content. Ignore length unless it hurts the scales above. Do not reward confident tone.
Reply with only JSON: {"correctness": int, "completeness": int, "concision": int, "rationale": "<one sentence>"}"""


def judge_messages(user: str, response: str, references: list[str] | None) -> list[dict]:
    ref = ""
    if references:
        ref = "\n\nREFERENCE ANSWER(S):\n" + "\n---\n".join(references[:3])
    content = f"USER REQUEST:\n{user[:6000]}{ref}\n\nRESPONSE:\n{strip_thinking(response)[:4000] or '(empty)'}"
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": content}]


def parse_judgement(text: str) -> dict | None:
    text = strip_thinking(text)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for k in ("correctness", "completeness", "concision"):
        try:
            v = int(round(float(obj.get(k))))
        except (TypeError, ValueError):
            return None
        out[k] = min(5, max(1, v))
    out["rationale"] = str(obj.get("rationale", ""))[:300]
    return out


def _hash_frac(s: str) -> float:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _id_file(name: str) -> set[str] | None:
    p = repo_path("data", name)
    return {l.strip() for l in open(p, encoding="utf-8") if l.strip()} if p.exists() else None


def select_prompts(bench: list[dict], mode: str, n_per_usecase: int) -> list[dict]:
    """judge_reference: open-ended prompts (all if n_per_usecase <= 0, else a per-use-case cap)
    validation:      auto-graded prompts, to measure judge-vs-grader agreement
    depth_subset:    prompts of the thinking-arm subset (depth labels for `deep` mode)"""
    labelled = _id_file("main_ids.txt")
    if labelled is not None:
        bench = [r for r in bench if r["id"] in labelled or r["id"].startswith("fresh:")]
    if mode == "judge_reference":
        bench = [r for r in bench if r["grader"] == "judge_reference"]
        if n_per_usecase <= 0:
            return bench
    elif mode == "validation":
        bench = [r for r in bench if r["grader"] not in ("judge_reference",)]
    elif mode == "depth_subset":
        sub = _id_file("think_subset.txt") or set()
        bench = [r for r in bench if r["id"] in sub]
    by_uc: dict[str, list[dict]] = {}
    for r in sorted(bench, key=lambda r: _hash_frac("judge:" + r["id"])):
        by_uc.setdefault(r["use_case"], []).append(r)
    return [r for rs in by_uc.values() for r in rs[:n_per_usecase]]


def references_for(rec: dict) -> list[str] | None:
    g = rec["gold"]
    if "references" in g:
        return g["references"]
    if "answers" in g and g["answers"]:
        return [", ".join(map(str, g["answers"][:5]))]
    if "value" in g:
        return [str(g["value"])]
    if "letter" in g:
        return [f"Option {g['letter']}"]
    return None


def run(judge_id: str, url: str, mode: str, arms: list[str], n_per_usecase: int, workers: int,
        bench_path=None, label_dir=None, out_dir=None):
    bench = list(read_jsonl(bench_path or repo_path("data", "benchmark.jsonl")))
    prompts = {r["id"]: r for r in select_prompts(bench, mode, n_per_usecase)}
    out = (out_dir or repo_path("runs", "judge")) / f"{judge_id}__{mode}.jsonl"
    done = done_keys(out, ("prompt_id", "arm"))
    jobs = []
    for arm in arms:
        for g in read_jsonl((label_dir or repo_path("runs", "labels")) / f"{arm}.jsonl"):
            if g["prompt_id"] in prompts and (g["prompt_id"], arm) not in done:
                jobs.append((prompts[g["prompt_id"]], g))
    print(f"[judge {judge_id}/{mode}] {len(jobs)} judgements to run", flush=True)
    backend = ServerBackend(url)

    def work(job):
        rec, g = job
        msgs = judge_messages(rec["user"], g["text"], references_for(rec))
        for attempt in range(3):
            try:
                res = backend.generate(msgs, max_tokens=2048, temperature=0.0, thinking=False, logprobs=False,
                                       template_kwargs={"reasoning_effort": "low"})
                j = parse_judgement(res.text)
                if j:
                    return {"prompt_id": rec["id"], "arm": g["arm"], "judge": judge_id, "mode": mode,
                            "auto_score": g.get("score"), **j, "ts": time.time()}
            except Exception:
                time.sleep(2 * (attempt + 1))
        return None

    buf, n = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(work, j) for j in jobs]):
            r = f.result()
            if r:
                buf.append(r)
                n += 1
            if len(buf) >= 20:
                append_jsonl(out, buf)
                buf.clear()
    if buf:
        append_jsonl(out, buf)
    print(f"[judge {judge_id}/{mode}] wrote {n}", flush=True)


def main():
    from .arms import load_pool

    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-id", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--prompts-filter", choices=["judge_reference", "depth_subset", "validation"], required=True)
    ap.add_argument("--arms", nargs="*", default=["all"])
    ap.add_argument("--n-per-usecase", type=int, default=150)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--bench", help="prompt file (default data/benchmark.jsonl; data/fresh_set.jsonl for the blind set)")
    a = ap.parse_args()
    arms = load_pool().arm_ids if a.arms == ["all"] else a.arms
    run(a.judge_id, a.url, a.prompts_filter, arms, a.n_per_usecase, a.workers, bench_path=a.bench)


if __name__ == "__main__":
    main()
