"""Automatic hallucination label: h(question, model answer) = 1 when the answer asserts something the task shows to
be invented, 0 when it does not, None where the task cannot tell a hallucination from another error.

  reading QA        unanswerable answered; or a wrong answer whose content words are mostly absent from the passage
  closed-book trivia  a wrong answer given without abstaining
  tool calls        a function not offered, an argument the schema lacks, or a string value found nowhere
  SQL / Python      invented table, column, function, name or module
  triage            an intent that is not in the list
  extraction        a free-text value absent from the source (enums and values with digits excluded)
Multiple choice, maths, tables and drafting: undefined. Validation: scripts/hallucination.py, reports/hallucination/.
"""
from __future__ import annotations

import json
import re

import numpy as np

from .data.graders import extract_json, normalize_answer, strip_thinking

ABSTAIN = re.compile(r"(unanswerable|no answer|(?:not|n't) (?:\w+ )?(?:mention|state|provide|contain|say|specif|include|give|know|sure)\w*"
                     r"|not in the (?:passage|context|text)|cannot be (?:determined|answered)|no information|unknown|i don'?t know)", re.I)
STOP = set("a an the of in on at to for and or is was are be by with as from that this it its his her their".split())


def content_tokens(s: str) -> list[str]:
    return [t for t in normalize_answer(s).split() if t not in STOP]


def tools_of(system: str) -> list[dict]:
    m = re.search(r"JSON schemas\):\n(.*)\n\nDecide", system, re.S)
    if not m:
        return []
    try:
        tl = json.loads(m.group(1))
    except json.JSONDecodeError:
        return []
    out = []
    for t in tl if isinstance(tl, list) else []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        params = f.get("parameters") or {}
        props = params.get("properties", params) if isinstance(params, dict) else {}
        out.append({"name": f.get("name"), "params": set(props) if isinstance(props, dict) else set()})
    return out


def calls_of(text: str) -> list[dict] | None:
    obj = extract_json(text)
    if obj is None:
        return None
    obj = obj if isinstance(obj, list) else [obj]
    calls = []
    for c in obj:
        if not isinstance(c, dict):
            continue
        if "name" in c:
            calls.append({"name": c["name"], "arguments": c.get("arguments") or c.get("parameters") or {}})
        elif len(c) == 1:
            k, v = next(iter(c.items()))
            calls.append({"name": k, "arguments": v if isinstance(v, dict) else {}})
    return calls or None


def gold_values(gold: dict) -> set[str]:
    vals = set()
    for c in gold.get("calls", []):
        for v in (c.get("arguments") or {}).values():
            for x in (v if isinstance(v, list) else [v]):
                vals.add(str(x).lower())
    return vals


def halluc(rec: dict, out: dict) -> float | None:
    g, gold = rec["grader"], rec.get("gold") or {}
    if isinstance(gold, str):
        try:
            gold = json.loads(gold)
        except json.JSONDecodeError:
            gold = {}
    text = strip_thinking(out.get("text") or "").strip()
    score, gd = out.get("score"), out.get("grade_details") or {}
    if score is None or not text:
        return None
    if g == "squad_f1":
        if not gold.get("answers"):
            return float(score < 1)                     # should have said "unanswerable"
        if score >= 0.5 or ABSTAIN.search(text):
            return 0.0
        passage = set(content_tokens(rec["user"]))
        toks = content_tokens(text)
        if not toks:
            return None
        return float(np.mean([t in passage for t in toks]) < 0.5)
    if g == "exact_match" and rec["source"].startswith("triviaqa"):
        return 0.0 if score >= 1 or ABSTAIN.search(text) else 1.0
    if g == "function_call":
        calls = calls_of(text)
        if not calls:
            return None
        tools = {t["name"]: t["params"] for t in tools_of(rec.get("system", ""))}
        if not tools:
            return None
        ok_vals, user = gold_values(gold), rec["user"].lower()
        for c in calls:
            if c["name"] not in tools:
                return 1.0
            args = c["arguments"] if isinstance(c["arguments"], dict) else {}
            if tools[c["name"]] and any(k not in tools[c["name"]] for k in args):
                return 1.0
            for v in args.values():
                if isinstance(v, str) and len(v) >= 3 and v.lower() not in user and v.lower() not in ok_vals:
                    return 1.0
        return 0.0
    if g == "sql_exec":
        err = str(gd.get("error", ""))
        if re.search(r"no such (table|column|function)", err, re.I):
            return 1.0
        return None if err else 0.0
    if g == "code_exec":
        err = str(gd.get("error", ""))
        if re.search(r"NameError|AttributeError|ImportError|ModuleNotFoundError", err):
            return 1.0
        return None if re.search(r"SyntaxError|IndentationError", err) else 0.0
    if g == "label_match":
        return float(gd.get("pred") is None)
    if g == "json_match":
        obj = extract_json(text)
        if not isinstance(obj, dict):
            return None
        doc, schema = normalize_answer(rec["user"]), normalize_answer(rec.get("system", ""))
        # free-text values only: schema enums ("high", "on_site") and reformatted dates / numbers are not inventions
        strs = [v for v in obj.values() if isinstance(v, str) and len(v) >= 3 and not re.search(r"\d", v)
                and normalize_answer(v) not in schema]
        return float(any(normalize_answer(s) and normalize_answer(s) not in doc for s in strs))
    return None


def h_matrix(data, recs, labels) -> np.ndarray:
    H = np.full((len(data), len(data.arm_ids)), np.nan)
    for i, pid in enumerate(map(str, data.ids)):
        for k, a in enumerate(data.arm_ids):
            o = labels.get((pid, a))
            if o is not None and pid in recs:
                v = halluc(recs[pid], o)
                if v is not None:
                    H[i, k] = v
    return H
