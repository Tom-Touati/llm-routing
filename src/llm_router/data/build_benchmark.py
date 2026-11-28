"""Build the routing benchmark: one JSONL record per prompt.

Record schema:
  id, use_case, source, grader,
  system      - format instructions (never shown to the router)
  user        - the user's message; this is also `route_text`, the only thing the router sees
  gold        - whatever the grader needs
  meta        - category / difficulty / language etc. for slicing

Usage (research box):  python -m llm_router.data.build_benchmark --out data/benchmark.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from typing import Callable, Iterator

from ..io_utils import load_yaml, repo_path, write_jsonl

SYS_MC = "Answer the multiple-choice question. Think briefly if needed, then end with a final line of the form 'Answer: <letter>'."
SYS_NUM = "Solve the problem. Show brief working, then end with a final line of the form 'Answer: <number>'."
SYS_CODE = "You are an expert Python programmer. Reply with one ```python code block containing the complete solution (imports included). Do not include tests, example usage or prints."
SYS_SQL = "You write SQLite queries. Reply with one ```sql code block containing a single query that answers the question."
SYS_SPAN = "Answer using only the passage. Reply with the shortest phrase that answers the question (a few words), no explanation."
SYS_SPAN_V2 = SYS_SPAN + " If the passage does not contain the answer, reply exactly 'unanswerable'."
SYS_SHORT = "Answer the question with a short phrase (a few words). No explanation."
SYS_TABLE = "Answer the question using the table. Reply with only the answer; if there are several values, separate them with commas."
SYS_SUMMARY = "Summarize the text in 2-3 sentences, keeping the key facts, decisions and people involved."
SYS_REWRITE = "Follow the editing instruction. Reply with only the edited text."
SYS_TOOLS = ("You can call the following functions (JSON schemas):\n{tools}\n\n"
             "Decide which function call(s) answer the user's request. Reply with only a JSON list of calls, "
             "e.g. [{{\"name\": \"fn\", \"arguments\": {{\"arg\": 1}}}}]. Use exactly the function and argument names given.")


def _rec(name, uc, grader, system, user, gold, rid, meta=None) -> dict:
    return {"id": f"{name}:{rid}", "use_case": uc, "source": name, "grader": grader, "system": system,
            "user": user.strip(), "gold": gold, "meta": meta or {}}


def _load(cfg: dict):
    from datasets import load_dataset

    config = cfg.get("config")
    return load_dataset(cfg["hf_id"], None if config in (None, "default") else config, split=cfg["split"])


# ----------------------------------------------------------------------------- adapters

def ad_mbpp(ds, cfg) -> Iterator[dict]:
    for r in ds:
        tests = "\n".join(r["test_list"])
        user = f"{r['text']}\nYour code should pass this test:\n{r['test_list'][0]}"
        gold = {"tests": tests, "setup": r.get("test_setup_code") or ""}
        yield _rec(cfg["name"], cfg["use_case"], "code_exec", SYS_CODE, user, gold, r["task_id"])


def ad_gretel(ds, cfg) -> Iterator[dict]:
    from .graders import run_sql

    for i, r in enumerate(ds):
        gold_sql, ctx = r["sql"].strip(), r["sql_context"]
        if not gold_sql.upper().startswith("SELECT") or "INSERT INTO" not in ctx.upper():
            continue
        ok, rows = run_sql(ctx, gold_sql)
        if not ok or rows is None or len(rows) == 0:
            continue
        user = f"Database schema and data:\n{ctx}\n\nQuestion: {r['sql_prompt']}"
        yield _rec(cfg["name"], cfg["use_case"], "sql_exec", SYS_SQL, user, {"context": ctx, "sql": gold_sql},
                   r.get("id", i), {"category": r.get("sql_complexity"), "domain": r.get("domain")})


def ad_squad(ds, cfg) -> Iterator[dict]:
    v2 = cfg["name"] == "squad_v2"
    for r in ds:
        user = f"Passage:\n{r['context']}\n\nQuestion: {r['question']}"
        answers = list(dict.fromkeys(r["answers"]["text"]))
        yield _rec(cfg["name"], cfg["use_case"], "squad_f1", SYS_SPAN_V2 if v2 else SYS_SPAN, user,
                   {"answers": answers}, r["id"], {"unanswerable": v2 and not answers})


def ad_hotpot(ds, cfg) -> Iterator[dict]:
    for r in ds:
        ctx = r["context"]
        passage = "\n\n".join(f"{t}: {''.join(s)}" for t, s in zip(ctx["title"], ctx["sentences"]))
        user = f"Passage:\n{passage}\n\nQuestion: {r['question']}"
        yield _rec(cfg["name"], cfg["use_case"], "squad_f1", SYS_SPAN, user, {"answers": [r["answer"]]}, r["id"],
                   {"category": r["type"], "difficulty": r["level"]})


def ad_dialogsum(ds, cfg) -> Iterator[dict]:
    groups: dict[str, dict] = {}
    for r in ds:
        key = re.sub(r"_\d+$", "", str(r["id"]))
        g = groups.setdefault(key, {"dialogue": r["dialogue"], "refs": [], "topic": r.get("topic")})
        g["refs"].append(r["summary"])
    for key, g in groups.items():
        yield _rec(cfg["name"], cfg["use_case"], "judge_reference", SYS_SUMMARY,
                   f"Summarize this conversation:\n{g['dialogue']}", {"references": g["refs"]}, key, {"topic": g["topic"]})


def ad_summ(ds, cfg) -> Iterator[dict]:
    f = cfg["fields"]
    what = "meeting transcript" if cfg["name"] == "meetingbank" else "conversation"
    for i, r in enumerate(ds):
        yield _rec(cfg["name"], cfg["use_case"], "judge_reference", SYS_SUMMARY,
                   f"Summarize this {what}:\n{r[f['context']]}", {"references": [r[f["reference"]]]}, r.get(f.get("id", "id"), i))


def ad_banking(ds, cfg) -> Iterator[dict]:
    names = ds.features["label"].names
    system = ("You triage customer-support messages for a bank. Choose the single best intent from this list and "
              "reply with the intent name only:\n" + ", ".join(names))
    for i, r in enumerate(ds):
        yield _rec(cfg["name"], cfg["use_case"], "label_match", system,
                   f"Which support intent does this customer message belong to?\n\"{r['text']}\"",
                   {"label": names[r["label"]], "label_names": names}, i)


def ad_liquid(ds, cfg) -> Iterator[dict]:
    for r in ds:
        if r.get("language") not in (None, "en"):
            continue
        try:
            obj = json.loads(r["extraction"])
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        system = f"Extract the information as JSON that matches this schema. Reply with only the JSON object.\nSchema:\n{r['schema']}"
        yield _rec(cfg["name"], cfg["use_case"], "json_match", system,
                   f"Extract the structured fields from this document:\n{r['document']}", {"object": obj}, r["id"],
                   {"category": r.get("doc_type")})


def ad_gsm8k(ds, cfg) -> Iterator[dict]:
    for i, r in enumerate(ds):
        val = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        yield _rec(cfg["name"], cfg["use_case"], "numeric", SYS_NUM, r["question"], {"value": val}, i)


def ad_finqa(ds, cfg) -> Iterator[dict]:
    for r in ds:
        q = r["query"]
        q = re.sub(r"\s*Answer:\s*$", "", q)
        try:
            val = float(str(r["answer"]).replace(",", "").replace("%", ""))
        except ValueError:
            continue
        yield _rec(cfg["name"], cfg["use_case"], "numeric", SYS_NUM, q,
                   {"value": val, "rel_tol": 1e-2, "allow_pct_scale": True}, r["id"])


def ad_wtq(ds, cfg) -> Iterator[dict]:
    for r in ds:
        if not str(r["id"]).startswith("nu-"):
            continue
        user = f"Table:\n{r['table_md']}\n\nQuestion: {r['question']}"
        yield _rec(cfg["name"], cfg["use_case"], "exact_match", SYS_TABLE, user,
                   {"answers": list(r["answers"]), "require_all": True, "max_words": 40}, r["id"])


_BFCL_KEEP = {"simple", "multiple", "parallel", "parallel_multiple", "live_simple", "live_multiple",
              "live_parallel", "live_parallel_multiple"}


def ad_bfcl(ds, cfg) -> Iterator[dict]:
    for r in ds:
        if r.get("test_category") not in _BFCL_KEEP or r.get("language") not in (None, "python", "Python"):
            continue
        turns = json.loads(r["turns"]) if isinstance(r["turns"], str) else r["turns"]
        msgs = turns[0] if turns and isinstance(turns[0], list) else turns
        user_msgs = [m["content"] for m in msgs if m.get("role") == "user"]
        if not user_msgs:
            continue
        tools = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
        gt = json.loads(r["ground_truth"]) if isinstance(r["ground_truth"], str) else r["ground_truth"]
        calls = [{"name": name, "arguments": args} for c in gt for name, args in c.items()]
        if not calls:
            continue
        system = SYS_TOOLS.format(tools=json.dumps(tools, ensure_ascii=False))
        yield _rec(cfg["name"], cfg["use_case"], "function_call", system, user_msgs[-1],
                   {"calls": calls, "bfcl": True}, r["id"], {"category": r["test_category"]})


def ad_xlam(ds, cfg) -> Iterator[dict]:
    for i, r in enumerate(ds):
        if r.get("origin") != "xLAM":
            continue
        try:
            tools, answers = json.loads(r["tools"]), json.loads(r["answers"])
        except (json.JSONDecodeError, TypeError):
            continue
        if not answers:
            continue
        system = SYS_TOOLS.format(tools=json.dumps(tools, ensure_ascii=False))
        yield _rec(cfg["name"], cfg["use_case"], "function_call", system, r["query"], {"calls": answers}, r.get("id", i))


def ad_ifeval(ds, cfg) -> Iterator[dict]:
    for r in ds:
        gold = {"key": r["key"], "prompt": r["prompt"], "instruction_id_list": list(r["instruction_id_list"]),
                "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in r["kwargs"]]}
        yield _rec(cfg["name"], cfg["use_case"], "ifeval", "", r["prompt"], gold, r["key"])


def ad_coedit(ds, cfg) -> Iterator[dict]:
    for r in ds:
        yield _rec(cfg["name"], cfg["use_case"], "judge_reference", SYS_REWRITE, r["src"], {"references": [r["tgt"]]},
                   r["_id"], {"category": r.get("task")})


def ad_mmlu(ds, cfg) -> Iterator[dict]:
    for i, r in enumerate(ds):
        opts = "\n".join(f"{L}. {c}" for L, c in zip("ABCD", r["choices"]))
        yield _rec(cfg["name"], cfg["use_case"], "mc_letter", SYS_MC, f"{r['question']}\n\n{opts}",
                   {"letter": "ABCD"[r["answer"]], "n_choices": 4}, i, {"category": r["subject"]})


def ad_arc(ds, cfg) -> Iterator[dict]:
    for r in ds:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        letters = "ABCDE"[: len(labels)]
        opts = "\n".join(f"{L}. {t}" for L, t in zip(letters, texts))
        if r["answerKey"] not in labels:
            continue
        gold_letter = letters[labels.index(r["answerKey"])]
        yield _rec(cfg["name"], cfg["use_case"], "mc_letter", SYS_MC, f"{r['question']}\n\n{opts}",
                   {"letter": gold_letter, "n_choices": len(labels)}, r["id"])


def ad_trivia(ds, cfg) -> Iterator[dict]:
    for r in ds:
        a = r["answer"]
        aliases = list(dict.fromkeys([a["value"]] + list(a.get("aliases", [])) + list(a.get("normalized_aliases", []))))
        yield _rec(cfg["name"], cfg["use_case"], "exact_match", SYS_SHORT, r["question"],
                   {"answers": aliases, "max_words": 25}, r["question_id"])


ADAPTERS: dict[str, Callable] = {
    "mbpp": ad_mbpp, "gretel_text_to_sql": ad_gretel, "squad_v2": ad_squad, "squad_v1": ad_squad,
    "hotpotqa_distractor": ad_hotpot, "dialogsum": ad_dialogsum, "samsum": ad_summ, "meetingbank": ad_summ,
    "banking77": ad_banking, "liquid_structured_extraction": ad_liquid, "gsm8k": ad_gsm8k, "finqa": ad_finqa,
    "wikitablequestions": ad_wtq, "bfcl_v3_ast": ad_bfcl, "xlam_function_calling": ad_xlam, "ifeval": ad_ifeval,
    "coedit_rewriting": ad_coedit, "mmlu": ad_mmlu, "arc_challenge": ad_arc, "triviaqa_nocontext": ad_trivia,
}


def _stable_key(rec_id: str, seed: int) -> str:
    return hashlib.sha1(f"{seed}:{rec_id}".encode()).hexdigest()


def sample_records(recs: list[dict], n: int, seed: int) -> list[dict]:
    """Deterministic sample, stratified over meta.category when present (e.g. MMLU subjects)."""
    recs = sorted(recs, key=lambda r: _stable_key(r["id"], seed))
    if len(recs) <= n:
        return recs
    cats = [r["meta"].get("category") for r in recs]
    if any(c is not None for c in cats) and len(set(cats)) > 1:
        buckets: dict = {}
        for r in recs:
            buckets.setdefault(r["meta"].get("category"), []).append(r)
        out, queues = [], list(buckets.values())
        while len(out) < n:  # round-robin across categories
            for q in queues:
                if q and len(out) < n:
                    out.append(q.pop(0))
        return out
    return recs[:n]


def build(out: str, scale: float = 1.0, only: list[str] | None = None) -> list[dict]:
    bcfg = load_yaml(repo_path("configs", "benchmark.yaml"))
    dcfgs = {d["name"]: d for d in load_yaml(repo_path("configs", "datasets.yaml"))}
    seed, max_chars = bcfg["seed"], bcfg.get("max_user_chars", 7000)
    allrecs = []
    for name, n in bcfg["sample"].items():
        if only and name not in only:
            continue
        cfg = dcfgs[name]
        ds = _load(cfg)
        recs = [r for r in ADAPTERS[name](ds, cfg) if len(r["user"]) + len(r["system"]) <= max_chars + 6000 and len(r["user"]) <= max_chars]
        recs = list({r["id"]: r for r in reversed(recs)}.values())[::-1]  # some sources repeat ids (TriviaQA)
        picked = sample_records(recs, int(round(n * scale)), seed)
        print(f"{name:32s} available={len(recs):6d} picked={len(picked)}")
        allrecs += picked
    ids = Counter(r["id"] for r in allrecs)
    dup = [k for k, v in ids.items() if v > 1]
    if dup:
        raise ValueError(f"duplicate ids: {dup[:5]}")
    write_jsonl(out, allrecs)
    print(f"wrote {len(allrecs)} prompts to {out}; by use case: {dict(Counter(r['use_case'] for r in allrecs))}")
    return allrecs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(repo_path("data", "benchmark.jsonl")))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    build(a.out, a.scale, a.only)


if __name__ == "__main__":
    main()
