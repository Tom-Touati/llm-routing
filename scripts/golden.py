"""Golden answers from a heavy model, for questions whose dataset has no reference answer (MBPP: tests only;
IFEval: checkers only). Each answer is graded by the dataset's own checker and kept only if it passes, so a
golden answer is never a guess. Used only for TRAINING questions (first wave + second-wave `train`).

  python scripts/golden.py --url http://127.0.0.1:8099 --model-id gpt-oss-20b --workers 16
Writes runs/golden/golden.jsonl: {prompt_id, source, model, text, score, passed, attempt}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.answer_space import NEEDS_GOLDEN  # noqa: E402
from llm_router.backends import ServerBackend  # noqa: E402
from llm_router.data.graders import grade, strip_thinking  # noqa: E402
from llm_router.io_utils import append_jsonl, done_keys, read_jsonl  # noqa: E402
from llm_router.labelling.run_generation import messages_for  # noqa: E402


def targets():
    main = {l.strip() for l in open(ROOT / "data" / "main_ids.txt") if l.strip()}
    recs = [r for r in read_jsonl(ROOT / "data" / "benchmark.jsonl") if r["id"] in main and r["source"] in NEEDS_GOLDEN]
    more = ROOT / "data" / "benchmark_more.jsonl"
    if more.exists():
        split = json.loads((ROOT / "data" / "more_split.json").read_text())
        split = split.get("split", split)
        ids = {l.strip() for l in open(ROOT / "data" / "more_ids_4000.txt") if l.strip()}
        # second wave: `train` only. Nothing is generated for a fresh_test prompt.
        recs += [r for r in read_jsonl(more) if r["id"] in ids and split.get(r["id"]) == "train" and r["source"] in NEEDS_GOLDEN]
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model-id", default="gpt-oss-20b")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    recs = targets()
    out = ROOT / "runs" / "golden" / "golden.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {k[0] for k in done_keys(out, ("prompt_id",))}
    todo = [r for r in recs if r["id"] not in done]
    print(f"[golden] {len(recs)} targets, {len(done)} done, {len(todo)} to go", flush=True)
    if a.dry:
        return
    be = ServerBackend(a.url)

    def work(rec):
        best = None
        for k in range(a.attempts):
            try:
                g = be.generate(messages_for(rec), max_tokens=3072, temperature=0.0 if k == 0 else 0.7, thinking=False,
                                logprobs=False, template_kwargs={"reasoning_effort": "medium"})
            except Exception as e:  # noqa: BLE001
                print(f"[golden] error {rec['id']}: {e!r}", flush=True)
                time.sleep(3)
                continue
            text = strip_thinking(g.text).strip()
            sc = grade(rec["grader"], text, rec["gold"]).score
            row = {"prompt_id": rec["id"], "source": rec["source"], "model": a.model_id, "text": text,
                   "score": sc, "passed": bool(sc >= 1.0 - 1e-9), "attempt": k}
            if row["passed"]:
                return row
            best = row if best is None or sc > best["score"] else best
        return best

    t0, n, buf = time.time(), 0, []
    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(work, r) for r in todo]):
            r = f.result()
            if r is None:
                continue
            buf.append(r)
            n += 1
            if len(buf) >= 20:
                append_jsonl(out, buf)
                buf.clear()
            if n % 100 == 0:
                print(f"[golden] {n}/{len(todo)} {n / (time.time() - t0):.2f}/s", flush=True)
    if buf:
        append_jsonl(out, buf)
    rows = list(read_jsonl(out))
    print(f"[golden] done: {sum(r['passed'] for r in rows)}/{len(rows)} passed their checks", flush=True)


if __name__ == "__main__":
    main()
