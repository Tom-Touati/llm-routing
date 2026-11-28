"""Blind validation material written by a large local model (never used for training or tuning).

  fresh       data/fresh_set.jsonl: natural, self-contained requests per internal use case, with a
              reference answer, in the style of the interview questions. Graded later by a judge from
              a DIFFERENT family than the generator.
  paraphrase  data/paraphrases.jsonl: 2 paraphrases of N test prompts, for routing-stability (flip rate).

  python scripts/fresh_set.py fresh --url http://127.0.0.1:8099 --per-use-case 20
  python scripts/fresh_set.py paraphrase --url http://127.0.0.1:8099 --n 300
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.backends import ServerBackend  # noqa: E402
from llm_router.io_utils import load_yaml, read_jsonl, write_jsonl  # noqa: E402

FRESH_PROMPT = """You are building a test set for an internal AI assistant used by employees of a large company.
Use case: {desc}

Write {n} realistic requests an employee might type for this use case. Requirements:
- self-contained: include any document, table, data or code the request refers to (keep inputs under 250 words)
- varied phrasing and topics; a mix of difficulty: about a third trivial, a third moderate, a third genuinely hard
- answerable by a careful expert without external tools or internet
- {style_hint}
For each request give a concise, correct reference answer.
Reply with only a JSON list: [{{"question": "...", "reference": "...", "difficulty": "easy|moderate|hard"}}]"""

STYLE_HINTS = ["vary the department (finance, HR, engineering, legal, sales, operations)",
               "write some requests informally and some formally",
               "include at least a few multi-step requests"]

PARA_PROMPT = """Paraphrase the following request in two different ways. Keep every fact, number, code and
constraint; change wording and sentence structure only. Reply with only a JSON list of two strings.

REQUEST:
{q}"""


def _json_list(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def fresh(url: str, per_use_case: int, batches: int = 3, generator: str = "judge_a"):
    be = ServerBackend(url)
    ucs = load_yaml(ROOT / "configs" / "use_cases.yaml")["use_cases"]
    out = []
    jobs = [(uc, spec, b) for uc, spec in ucs.items() for b in range(batches)]

    def work(job):
        uc, spec, b = job
        n = max(1, per_use_case // batches)
        for attempt in range(3):
            res = be.generate([{"role": "user", "content": FRESH_PROMPT.format(desc=spec["description"], n=n,
                                                                              style_hint=STYLE_HINTS[b % 3])}],
                              max_tokens=8000, temperature=0.8, seed=100 * b + attempt, logprobs=False,
                              template_kwargs={"reasoning_effort": "low"})
            items = _json_list(res.text)
            if items:
                return uc, items
        return uc, []

    with ThreadPoolExecutor(8) as ex:
        for uc, items in ex.map(work, jobs):
            for it in items:
                if not isinstance(it, dict) or not it.get("question"):
                    continue
                q = str(it["question"]).strip()
                hid = hashlib.sha1(q.encode()).hexdigest()[:10]
                out.append({"id": f"fresh:{uc}:{hid}", "use_case": uc, "source": f"fresh_{uc}", "grader": "judge_reference",
                            "system": "", "user": q, "gold": {"references": [str(it.get("reference", ""))]},
                            "meta": {"difficulty": it.get("difficulty"), "generator": generator}})
    seen, dedup = set(), []
    for r in out:
        if r["id"] not in seen:
            seen.add(r["id"])
            dedup.append(r)
    write_jsonl(ROOT / "data" / "fresh_set.jsonl", dedup)
    print(f"wrote {len(dedup)} fresh prompts")


def paraphrase(url: str, n: int, split_seed: int = 13):
    from llm_router.splits import split_assign
    import numpy as np

    be = ServerBackend(url)
    bench = list(read_jsonl(ROOT / "data" / "benchmark.jsonl"))
    split = split_assign(np.array([r["id"] for r in bench]), np.array([f"{r['use_case']}|{r['source']}" for r in bench]), seed=split_seed)
    test = [r for r, s in zip(bench, split) if s == "test" and len(r["user"]) < 2500]
    test = sorted(test, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())[:n]

    def work(r):
        res = be.generate([{"role": "user", "content": PARA_PROMPT.format(q=r["user"])}], max_tokens=3000,
                          temperature=0.7, logprobs=False, template_kwargs={"reasoning_effort": "low"})
        items = _json_list(res.text) or []
        return {"id": r["id"], "use_case": r["use_case"], "original": r["user"],
                "paraphrases": [p for p in items if isinstance(p, str)][:2]}

    with ThreadPoolExecutor(8) as ex:
        rows = [x for x in ex.map(work, test) if x["paraphrases"]]
    write_jsonl(ROOT / "data" / "paraphrases.jsonl", rows)
    print(f"wrote {len(rows)} paraphrase sets")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fresh", "paraphrase"])
    ap.add_argument("--url", required=True)
    ap.add_argument("--per-use-case", type=int, default=21)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--generator", default="judge_a")
    a = ap.parse_args()
    if a.what == "fresh":
        fresh(a.url, a.per_use_case, generator=a.generator)
    else:
        paraphrase(a.url, a.n)


if __name__ == "__main__":
    main()
