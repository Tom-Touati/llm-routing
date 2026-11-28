"""Requirement-level analysis: break each question into the requirements an answer must meet,
then grade every answer requirement by requirement.

  decompose   one pass over the labelled questions -> runs/facets/decomp.jsonl
              {prompt_id, requirements: [{id, text, type}], n_requirements}
  grade       stratified subset x arms -> runs/facets/grades.jsonl
              {prompt_id, arm, items: [{id, verdict, hallucinated, vague}], ...}

Requirement types are a fixed taxonomy, so they can be aggregated into per-model skill
profiles ("model X misses multi-step arithmetic 40% of the time") and learned as a skill
vector for routing (predicted from the question embedding at run time, so no LLM call is
needed on the laptop).

Run on the research box with a local judge (gpt-oss-20b, reasoning effort low):
  python -m llm_router.facets decompose --url http://127.0.0.1:8099 --workers 16
  python -m llm_router.facets grade --url http://127.0.0.1:8099 --n-per-usecase 50 --arms a b c --workers 16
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

REQUIREMENT_TYPES = {
    "factual_recall": "states facts from general knowledge that are not given in the prompt",
    "grounding": "answers from a document, table, conversation or data given in the prompt, without adding outside claims",
    "arithmetic": "performs numeric calculation, possibly multi-step",
    "reasoning": "logical deduction, multi-hop or step-by-step inference",
    "code": "writes code or a query that must run correctly",
    "tool_call": "selects the right function(s) and argument values",
    "extraction": "pulls specific fields, entities or values out of the input exactly",
    "classification": "chooses the right label or category from a set",
    "summary_coverage": "covers the key points, decisions or people of a text",
    "format_constraint": "obeys an explicit format, length, case, structure or wording constraint",
    "style_edit": "rewrites or edits text with the requested tone, clarity or correctness",
    "other": "anything that fits none of the above",
}
VERDICTS = ("addressed", "partial", "missed")

ANSWER_TYPES = ["number", "short_fact", "choice", "code", "sql", "json", "function_call", "label", "summary",
                "rewritten_text", "explanation", "list", "other"]

# One call per question produces a fixed-format "question card": the typed requirements (for
# skill profiles) plus descriptive fields that characterise what a good answer needs. The card is
# written WITHOUT seeing any reference answer ("expected_answer" is the annotator's own sketch),
# so using it as a representation cannot leak gold labels.
DECOMP_SYSTEM = """You analyse requests sent to an AI assistant and write a structured "question card".
1. requirements: the 1-4 distinct requirements a correct, complete answer must satisfy. Include explicit format or length instructions as their own requirement. Do not invent requirements. Give each a short description (at most 12 words) and exactly one type from:
""" + "\n".join(f"- {k}: {v}" for k, v in REQUIREMENT_TYPES.items()) + """
2. topics: 1-3 short topic phrases.
3. knowledge_fields: 1-3 fields of knowledge or expertise needed.
4. answer_type: one of """ + ", ".join(ANSWER_TYPES) + """.
5. expected_answer: your own brief sketch of a correct answer (at most 25 words).
6. useful_when: at most 15 words on when this answer is useful.
7. likely_pitfalls: at most 15 words on likely mistakes, confusions or hallucinations.
8. difficulty: 1 (trivial) to 5 (expert, multi-step).
9. language: the language of the request (ISO code).
Reply with only JSON:
{"requirements": [{"id": "r1", "text": "...", "type": "..."}], "topics": [], "knowledge_fields": [], "answer_type": "", "expected_answer": "", "useful_when": "", "likely_pitfalls": "", "difficulty": 1, "language": "en"}"""

CARD_FIELDS = ["topics", "knowledge_fields", "answer_type", "expected_answer", "useful_when", "likely_pitfalls", "difficulty", "language"]


def parse_card(text: str) -> dict:
    """Descriptive card fields (missing or malformed fields become None)."""
    obj = _json_obj(text) or {}
    card = {}
    for f in CARD_FIELDS:
        v = obj.get(f)
        if f in ("topics", "knowledge_fields"):
            v = [str(x)[:80] for x in v][:4] if isinstance(v, list) else None
        elif f == "difficulty":
            try:
                v = min(5, max(1, int(v)))
            except (TypeError, ValueError):
                v = None
        elif f == "answer_type":
            v = str(v).strip().lower() if v else None
            v = v if v in ANSWER_TYPES else ("other" if v else None)
        else:
            v = str(v)[:400] if v else None
        card[f] = v
    return card


def card_text(card: dict, requirements: list[dict] | None, question: str | None = None, missing: set[str] | None = None) -> str:
    """Serialise a card for embedding. Fields in `missing` are written as 'missing' (field dropout,
    so a representation can be trained to work when only part of the card is available)."""
    missing = missing or set()
    parts = []
    if question is not None:
        parts.append(f"question: {question if 'question' not in missing else 'missing'}")
    if requirements is not None:
        req = "; ".join(f"{r['type']}: {r['text']}" for r in requirements)
        parts.append(f"requirements: {req if 'requirements' not in missing else 'missing'}")
    for f in CARD_FIELDS:
        v = card.get(f)
        if isinstance(v, list):
            v = ", ".join(v)
        parts.append(f"{f}: {'missing' if f in missing or v in (None, '') else v}")
    return "\n".join(parts)


GRADE_SYSTEM = """You grade an AI assistant's answer requirement by requirement. For each listed requirement decide:
- verdict: "addressed" (fully and correctly met), "partial" (attempted but incomplete or partly wrong) or "missed" (absent or wrong)
- hallucinated: true if, for this requirement, the answer states something false, unsupported by the input, or invented
- vague: true if the answer hedges or stays generic instead of committing to a specific answer for this requirement
If a reference answer is given, use it to judge correctness (wording may differ). Judge only what is written.
Reply with only JSON: {"items": [{"id": "r1", "verdict": "...", "hallucinated": false, "vague": false}]}"""


def _hash(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def _json_obj(text: str) -> dict | None:
    text = strip_thinking(text)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def parse_decomposition(text: str) -> list[dict] | None:
    obj = _json_obj(text)
    if not obj or not isinstance(obj.get("requirements"), list):
        return None
    out = []
    for i, r in enumerate(obj["requirements"][:5]):
        if not isinstance(r, dict) or not str(r.get("text", "")).strip():
            continue
        t = str(r.get("type", "other")).strip().lower()
        out.append({"id": f"r{i + 1}", "text": str(r["text"]).strip()[:300], "type": t if t in REQUIREMENT_TYPES else "other"})
    return out or None


def parse_grades(text: str, req_ids: list[str]) -> list[dict] | None:
    obj = _json_obj(text)
    if not obj or not isinstance(obj.get("items"), list):
        return None
    by_id = {str(it.get("id")): it for it in obj["items"] if isinstance(it, dict)}
    items = []
    for rid in req_ids:
        it = by_id.get(rid)
        if it is None:
            return None
        v = str(it.get("verdict", "")).strip().lower()
        if v not in VERDICTS:
            return None
        items.append({"id": rid, "verdict": v, "hallucinated": bool(it.get("hallucinated", False)),
                      "vague": bool(it.get("vague", False))})
    return items


def request_text(rec: dict) -> str:
    sys_part = f"[Instructions given to the assistant]\n{rec['system'][:2500]}\n\n" if rec.get("system") else ""
    return f"{sys_part}[User request]\n{rec['user'][:6000]}"


def _call(be: ServerBackend, system: str, user: str, max_tokens: int = 2048) -> str:
    return be.generate([{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=max_tokens,
                       temperature=0.0, logprobs=False, template_kwargs={"reasoning_effort": "low"}).text


def _labelled_ids() -> set[str] | None:
    p = repo_path("data", "main_ids.txt")
    return {l.strip() for l in open(p, encoding="utf-8") if l.strip()} if p.exists() else None


def run_decompose(url: str, workers: int, judge_id: str, max_tokens: int = 2048):
    bench = list(read_jsonl(repo_path("data", "benchmark.jsonl")))
    keep = _labelled_ids()
    bench = [r for r in bench if keep is None or r["id"] in keep]
    out = repo_path("runs", "facets", "decomp.jsonl")
    done = {k[0] for k in done_keys(out, ("prompt_id",))}
    todo = [r for r in bench if r["id"] not in done]
    print(f"[decompose] {len(done)} done, {len(todo)} to go", flush=True)
    be = ServerBackend(url)

    def work(rec):
        for attempt in range(3):
            try:
                raw = _call(be, DECOMP_SYSTEM, request_text(rec), max_tokens)
                reqs = parse_decomposition(raw)
                if reqs:
                    return {"prompt_id": rec["id"], "use_case": rec["use_case"], "judge": judge_id,
                            "requirements": reqs, "n_requirements": len(reqs), "card": parse_card(raw), "ts": time.time()}
            except Exception:
                time.sleep(2 * (attempt + 1))
        return None

    _drain(work, todo, out, workers, "decompose")


def references_for(rec: dict) -> list[str] | None:
    from .judge import references_for as rf

    return rf(rec)


def run_grade(url: str, workers: int, judge_id: str, arms: list[str], n_per_usecase: int):
    bench = {r["id"]: r for r in read_jsonl(repo_path("data", "benchmark.jsonl"))}
    decomp = {r["prompt_id"]: r for r in read_jsonl(repo_path("runs", "facets", "decomp.jsonl"))}
    by_uc: dict[str, list[str]] = {}
    for pid in sorted(decomp, key=lambda p: _hash("facet:" + p)):
        by_uc.setdefault(bench[pid]["use_case"], []).append(pid)
    chosen = {p for ps in by_uc.values() for p in ps[:n_per_usecase]}
    out = repo_path("runs", "facets", "grades.jsonl")
    done = done_keys(out, ("prompt_id", "arm"))
    jobs = []
    for arm in arms:
        for g in read_jsonl(repo_path("runs", "labels", f"{arm}.jsonl")):
            if g["prompt_id"] in chosen and (g["prompt_id"], arm) not in done:
                jobs.append((bench[g["prompt_id"]], decomp[g["prompt_id"]], g))
    print(f"[grade] {len(jobs)} answer gradings to run", flush=True)
    be = ServerBackend(url)

    def work(job):
        rec, dec, g = job
        reqs = dec["requirements"]
        refs = references_for(rec)
        ref = ("\n\n[Reference answer]\n" + "\n---\n".join(refs[:2])[:2500]) if refs else ""
        req_list = "\n".join(f"{r['id']} ({r['type']}): {r['text']}" for r in reqs)
        user = f"{request_text(rec)}{ref}\n\n[Requirements]\n{req_list}\n\n[Answer]\n{strip_thinking(g['text'])[:3500] or '(empty)'}"
        for attempt in range(3):
            try:
                items = parse_grades(_call(be, GRADE_SYSTEM, user, 1536), [r["id"] for r in reqs])
                if items:
                    types = {r["id"]: r["type"] for r in reqs}
                    for it in items:
                        it["type"] = types[it["id"]]
                    return {"prompt_id": rec["id"], "arm": g["arm"], "use_case": rec["use_case"], "judge": judge_id,
                            "auto_score": g.get("score"), "items": items, "ts": time.time()}
            except Exception:
                time.sleep(2 * (attempt + 1))
        return None

    _drain(work, jobs, out, workers, "grade")


def _drain(work, jobs, out, workers, tag):
    buf, n, t0 = [], 0, time.time()
    with ThreadPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(work, j) for j in jobs]):
            r = f.result()
            if r:
                buf.append(r)
                n += 1
            if len(buf) >= 20:
                append_jsonl(out, buf)
                buf.clear()
            if n and n % 200 == 0:
                print(f"[{tag}] {n}/{len(jobs)}  {n / (time.time() - t0):.2f}/s", flush=True)
    if buf:
        append_jsonl(out, buf)
    print(f"[{tag}] wrote {n} of {len(jobs)} in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["decompose", "grade"])
    ap.add_argument("--url", required=True)
    ap.add_argument("--judge-id", default="gpt-oss-20b")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--n-per-usecase", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=2048)
    a = ap.parse_args()
    if a.what == "decompose":
        run_decompose(a.url, a.workers, a.judge_id, a.max_tokens)
    else:
        run_grade(a.url, a.workers, a.judge_id, a.arms, a.n_per_usecase)


if __name__ == "__main__":
    main()
