"""Reference-free checks on an answer, run before the user sees it (no gold answer needed).

Each check returns a short reason when the answer is broken or invents something the question itself can refute:
  empty / cut off at the token limit
  not one of the listed options        ("... as one of: a, b, c")
  not found in the provided text       (a short answer whose words are mostly absent from the passage in the question)
  extracted value not in the text      (JSON extraction: a free-text value that does not occur in the source)
  invalid JSON                         (the question asks for JSON)
  unknown function / argument          (the question offers function schemas)
  table or column does not exist       (SQL run against the CREATE TABLE statements in the question)
  SQL / Python syntax error
The engine retries once with the next-best model when a check fails. Offline effect: reports/error_analysis/guard.md.
"""
from __future__ import annotations

import ast
import json
import re
import sqlite3

from ..data.graders import extract_json, normalize_answer, strip_thinking

_ABSTAIN = re.compile(r"(unanswerable|no answer|(?:not|n't) (?:\w+ )?(?:mention|state|provide|contain|say|specif|include|give)\w*"
                      r"|not in the (?:passage|context|text)|cannot be (?:determined|answered)|no information|i don'?t know)", re.I)
_STOP = set("a an the of in on at to for and or is was are be by with as from that this it its his her their".split())


def _content(s: str) -> list[str]:
    return [t for t in normalize_answer(s).split() if t not in _STOP]


def _options(question: str) -> list[str] | None:
    m = re.search(r"\bone of[:\s]+(.+?)(?:\.\s|\n|$|:\s*[\"“])", question, re.I | re.S)
    if not m:
        return None
    opts = [o.strip(" .\"'“”") for o in re.split(r",|\bor\b", m.group(1)) if o.strip(" .\"'“”")]
    return opts if 2 <= len(opts) <= 40 and all(len(o) <= 60 for o in opts) else None


def _schemas(question: str) -> dict[str, set[str]]:
    out = {}
    for m in re.finditer(r"\[\s*\{.*?\}\s*\]", question, re.S):
        try:
            tl = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        for t in tl if isinstance(tl, list) else []:
            f = t.get("function", t) if isinstance(t, dict) else {}
            if isinstance(f, dict) and f.get("name") and ("parameters" in f or "description" in f):
                p = f.get("parameters") or {}
                props = p.get("properties", p) if isinstance(p, dict) else {}
                out[f["name"]] = set(props) if isinstance(props, dict) else set()
    return out


def _code(answer: str, lang: str) -> str | None:
    m = re.search(rf"```{lang}\s*\n(.*?)```", answer, re.S | re.I)
    return m.group(1) if m else None


def check_answer(question: str, answer: str, cut_off: bool = False) -> str | None:
    a = strip_thinking(answer or "").strip()
    if not a:
        return "empty answer"
    if cut_off:
        return "answer cut off at the token limit"
    opts = _options(question)
    if opts:
        sp = lambda s: normalize_answer(s.replace("_", " ").replace("-", " "))
        na = sp(a)
        if not any(sp(o) and sp(o) in na for o in opts):
            return "answer is not one of the listed options"
    tools = _schemas(question)
    if tools:
        obj = extract_json(a)
        calls = obj if isinstance(obj, list) else [obj] if isinstance(obj, dict) else []
        if not calls:
            return "no parseable function call"
        for c in calls:
            if not isinstance(c, dict):
                continue
            fn = c.get("function")                 # {"name": ..} or {"function": ..} or {"function": {"name": ..}}
            name = c.get("name") or (fn.get("name") if isinstance(fn, dict) else fn)
            args = (c.get("arguments") or c.get("parameters") or (fn.get("arguments") if isinstance(fn, dict) else None)
                    or {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if name not in tools:
                return f"calls a function that was not offered ({name})"
            if tools[name] and isinstance(args, dict) and any(k not in tools[name] for k in args):
                return f"uses an argument {name} does not have"
    if re.search(r"\bjson\b", question, re.I) and not tools:
        obj = extract_json(a)
        if obj is None:
            return "invalid JSON"
        if isinstance(obj, dict):
            src = normalize_answer(question)
            for v in obj.values():
                if isinstance(v, str) and len(v) >= 3 and not re.search(r"\d", v) and normalize_answer(v) not in src:
                    return f"extracted value not in the text ({v[:40]})"
    sql = _code(a, "sql")
    if sql is None:                       # an unfenced query at the start of the answer
        m = re.match(r"(?is)\s*((?:select|with)\b.*?)(?:;|\n\s*\n|$)", a)
        sql = m.group(1) if m else None
    if sql and re.search(r"create table", question, re.I):
        stmts = re.findall(r"(?is)(create table.*?;|insert into.*?;)", question)
        con = sqlite3.connect(":memory:")
        try:
            for s in stmts:
                try:
                    con.execute(s)
                except sqlite3.Error:
                    pass
            con.execute("EXPLAIN " + sql.strip().rstrip(";"))
        except sqlite3.Error as e:
            msg = str(e)
            if re.search(r"no such (table|column|function)", msg):
                return f"query uses something that does not exist ({msg})"
            if "syntax" in msg:
                return "SQL syntax error"
        finally:
            con.close()
    py = _code(a, "python")
    if py is not None:
        try:
            ast.parse(py)
        except SyntaxError:
            return "Python syntax error"
    long_ctx = len(question) >= 600 or re.search(r"passage:|context:|\"[^\"]{200,}\"", question, re.I)
    if long_ctx and len(a.split()) <= 30 and not _ABSTAIN.search(a) and not py and not sql:
        toks = _content(a)
        if len(toks) >= 2:
            src = set(_content(question))
            if sum(t in src for t in toks) / len(toks) < 0.5:
                return "answer not found in the provided text"
    return None
