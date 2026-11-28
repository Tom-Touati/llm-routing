"""Automatic graders. Every grader returns a score in [0, 1] (or None when a judge must score it).

Gold information lives in the prompt record's `gold` dict, so graders are pure functions of
(model output, gold) and can be re-run offline without regenerating.
"""
from __future__ import annotations

import json
import math
import os
import re
import string
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

# ----------------------------------------------------------------------------- text helpers

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove reasoning blocks emitted by thinking models (closed or left open)."""
    text = _THINK_RE.sub("", text or "")
    if "<think>" in text.lower():  # unclosed: the model ran out of tokens while thinking
        text = text[: text.lower().index("<think>")]
    return text.strip()


def normalize_answer(s: str) -> str:
    """SQuAD-style normalisation: lowercase, drop punctuation and articles, squeeze spaces."""
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


@dataclass
class Grade:
    score: float | None
    details: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- multiple choice

_LETTER_PATTERNS = [
    r"answer\s*(?:is|:)?\s*\(?\**\s*([A-J])\b",
    r"\*\*\(?([A-J])\)?[\.\):\*]",
    r"^\s*\(?([A-J])[\.\):]",
    r"^\s*\(?([A-J])\)?\s*$",
    r"\boption\s*\(?([A-J])\b",
    r"\(([A-J])\)",
]


def extract_letter(output: str, n_choices: int = 4) -> str | None:
    text = strip_thinking(output)
    valid = "ABCDEFGHIJ"[:n_choices]
    for pat in _LETTER_PATTERNS:
        matches = re.findall(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        matches = [m.upper() for m in matches if m.upper() in valid]
        if matches:
            return matches[-1] if pat.startswith("answer") else matches[0]
    # Last resort: a lone capital letter token.
    lone = [m for m in re.findall(r"\b([A-J])\b", text) if m in valid]
    return lone[0] if len(lone) == 1 else None


def grade_mc_letter(output: str, gold: dict) -> Grade:
    pred = extract_letter(output, gold.get("n_choices", 4))
    return Grade(float(pred == gold["letter"]), {"pred": pred})


# ----------------------------------------------------------------------------- short answers

def _alias_in(alias: str, raw: str, norm: str) -> bool:
    """Alias match on normalised text; numeric aliases also match numerically (e.g. '1,200' vs '1200.0')."""
    a = normalize_answer(alias)
    if a and re.search(rf"\b{re.escape(a)}\b", norm):
        return True
    v = _to_float(alias.strip()) if re.fullmatch(r"\s*-?[\d,]*\.?\d+\s*%?\s*", alias or "") else None
    if v is not None:
        return any(_to_float(m) is not None and math.isclose(_to_float(m), v, rel_tol=1e-6, abs_tol=1e-9)
                   for m in _NUM_RE.findall(raw))
    return False


def grade_exact_match(output: str, gold: dict) -> Grade:
    """Correct if an accepted alias (or, with require_all, every listed answer) appears in a short answer."""
    raw = strip_thinking(output)
    text = normalize_answer(raw)
    answers = [a for a in gold["answers"] if normalize_answer(a) or _to_float(str(a)) is not None]
    hits = [_alias_in(str(a), raw, text) for a in answers]
    hit = all(hits) if gold.get("require_all") else any(hits)
    too_long = len(text.split()) > gold.get("max_words", 60)
    return Grade(float(bool(hits) and hit and not too_long), {"hit": hit, "too_long": too_long})


def grade_squad_f1(output: str, gold: dict) -> Grade:
    text = strip_thinking(output)
    answers = gold.get("answers") or []
    if not answers:  # SQuAD v2 unanswerable
        abstain = bool(re.search(
            r"(no answer|(?:not|n't) (?:\w+ )?(?:mention|state|provide|contain|say|specif|include|give)\w*"
            r"|not in the (?:passage|context|text)|cannot be (?:determined|answered)|unanswerable|no information)",
            text, re.I))
        return Grade(float(abstain), {"unanswerable": True})
    f1 = max(token_f1(text, a) for a in answers)
    norm = normalize_answer(text)
    contained = any(normalize_answer(a) and re.search(rf"\b{re.escape(normalize_answer(a))}\b", norm) for a in answers)
    short = len(norm.split()) <= 30
    score = max(f1, 1.0 if (contained and short) else 0.0)
    return Grade(score, {"f1": round(f1, 4), "contained": contained})


# ----------------------------------------------------------------------------- numeric

_NUM_RE = re.compile(r"-?\$?\s?\d[\d,]*(?:\.\d+)?%?|-?\.\d+%?")


def _to_float(s: str) -> float | None:
    s = s.replace("$", "").replace(",", "").replace(" ", "")
    pct = s.endswith("%")
    s = s.rstrip("%")
    try:
        v = float(s)
    except ValueError:
        return None
    return v


def extract_final_number(output: str) -> float | None:
    text = strip_thinking(output)
    for pat in (r"\\boxed\{([^}]*)\}", r"####\s*([^\n]+)", r"answer\s*(?:is|:)\s*([^\n]+)"):
        m = re.findall(pat, text, flags=re.IGNORECASE)
        if m:
            nums = _NUM_RE.findall(m[-1])
            if nums:
                return _to_float(nums[0])
    nums = _NUM_RE.findall(text)
    return _to_float(nums[-1]) if nums else None


def numbers_match(pred: float | None, gold: float, rel_tol: float = 1e-4, allow_pct_scale: bool = False) -> bool:
    if pred is None:
        return False
    cands = [pred]
    if allow_pct_scale:
        cands += [pred / 100.0, pred * 100.0]
    return any(math.isclose(c, gold, rel_tol=rel_tol, abs_tol=1e-6) for c in cands)


def grade_numeric(output: str, gold: dict) -> Grade:
    pred = extract_final_number(output)
    ok = numbers_match(pred, float(gold["value"]), gold.get("rel_tol", 1e-4), gold.get("allow_pct_scale", False))
    return Grade(float(ok), {"pred": pred})


# ----------------------------------------------------------------------------- code execution

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(output: str) -> str:
    text = strip_thinking(output)
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        # Prefer the block that defines a function; otherwise the longest.
        with_def = [b for b in blocks if "def " in b]
        return max(with_def or blocks, key=len)
    if "```" in text:  # unterminated block
        return text.split("```", 1)[1].split("\n", 1)[-1]
    return text


def _limit_resources():  # pragma: no cover - POSIX only, runs in the child
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    os.setsid()


def run_python(program: str, timeout: float = 15.0) -> tuple[bool, str]:
    """Run untrusted model-written code in an isolated subprocess with resource limits.

    Intended to run on the disposable research instance, not on a workstation.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        kwargs: dict[str, Any] = dict(cwd=tmp, capture_output=True, text=True, timeout=timeout,
                                      env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"})
        if os.name == "posix":
            kwargs["preexec_fn"] = _limit_resources
        try:
            proc = subprocess.run([sys.executable, "-I", path], **kwargs)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return proc.returncode == 0, (proc.stderr or "")[-500:]


def grade_code_exec(output: str, gold: dict) -> Grade:
    code = extract_code(output)
    parts = [gold.get("setup", ""), code, "", gold["tests"]]
    if gold.get("entry_point") and "def check(" in gold["tests"]:
        parts.append(f"\ncheck({gold['entry_point']})\n")
    ok, err = run_python("\n".join(parts), timeout=gold.get("timeout", 15.0))
    return Grade(float(ok), {"error": err[-200:] if not ok else ""})


# ----------------------------------------------------------------------------- classification

def _norm_label(s: str) -> str:
    return " ".join(re.sub(r"[_\-/]+", " ", (s or "").lower()).split())


def grade_label_match(output: str, gold: dict) -> Grade:
    text = _norm_label(strip_thinking(output)).strip(" .\"'`*")
    labels = [_norm_label(l) for l in gold["label_names"]]
    target = _norm_label(gold["label"])
    if text in labels:
        pred = text
    else:
        hits = [l for l in labels if re.search(rf"\b{re.escape(l)}\b", text)]
        pred = max(hits, key=len) if hits else None
    return Grade(float(pred == target), {"pred": pred})


# ----------------------------------------------------------------------------- JSON / tool calls

def extract_json(output: str) -> Any:
    text = strip_thinking(output)
    for m in re.finditer(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL):
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    for cand in blocks + [text]:
        cand = cand.strip()
        firsts = {o: cand.find(o) for o in "[{"}
        order = sorted((("[", "]"), ("{", "}")), key=lambda oc: firsts[oc[0]] if firsts[oc[0]] != -1 else 1e9)
        for opener, closer in order:
            start = cand.find(opener)
            end = cand.rfind(closer)
            if start != -1 and end > start:
                try:
                    return json.loads(cand[start : end + 1])
                except json.JSONDecodeError:
                    continue
    return None


def _norm_value(v: Any) -> Any:
    if isinstance(v, str):
        s = v.strip().lower()
        try:
            return float(s)
        except ValueError:
            return s
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return [_norm_value(x) for x in v]
    if isinstance(v, dict):
        return {str(k).lower(): _norm_value(x) for k, x in v.items()}
    return v


def grade_json_match(output: str, gold: dict) -> Grade:
    pred = extract_json(output)
    target = gold["object"]
    if not isinstance(pred, dict):
        return Grade(0.0, {"parsed": False})
    p, t = _norm_value(pred), _norm_value(target)
    correct = sum(1 for k, v in t.items() if p.get(k) == v)
    return Grade(correct / max(len(t), 1), {"parsed": True})


def _as_calls(obj: Any) -> list[dict]:
    if obj is None:
        return []
    if isinstance(obj, dict):
        obj = [obj]
    calls = []
    for c in obj if isinstance(obj, list) else []:
        if not isinstance(c, dict):
            continue
        if "function" in c and isinstance(c["function"], dict):
            c = c["function"]
        args = c.get("arguments", c.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append({"name": str(c.get("name", "")).strip(), "arguments": _norm_value(args or {})})
    return calls


def _bfcl_call_ok(pred: dict, gold: dict) -> bool:
    """BFCL possible-answer format: gold arguments map to lists of acceptable values; '' in the
    list marks the argument as optional. Unexpected arguments make the call wrong."""
    if pred["name"] != gold["name"]:
        return False
    gargs = {str(k).lower(): v for k, v in gold["arguments"].items()}
    pargs = pred["arguments"] if isinstance(pred["arguments"], dict) else {}
    if any(k not in gargs for k in pargs):
        return False
    for k, acceptable in gargs.items():
        acceptable = acceptable if isinstance(acceptable, list) else [acceptable]
        optional = "" in acceptable
        if k not in pargs:
            if not optional:
                return False
            continue
        norm_acc = [_norm_value(a) for a in acceptable if a != ""]
        if pargs[k] not in norm_acc:
            return False
    return True


def grade_function_call(output: str, gold: dict) -> Grade:
    pred = _as_calls(extract_json(output))
    if gold.get("bfcl"):
        target = [{"name": c["name"], "arguments": c["arguments"]} for c in gold["calls"]]
        names_ok = sorted(c["name"] for c in pred) == sorted(c["name"] for c in target)
        remaining = list(pred)
        ok = len(pred) == len(target)
        for t in target:
            match = next((p for p in remaining if _bfcl_call_ok(p, t)), None)
            if match is None:
                ok = False
                break
            remaining.remove(match)
        return Grade(float(ok), {"names_ok": names_ok, "n_pred": len(pred)})
    target = _as_calls(gold["calls"])
    if not target:
        return Grade(None, {"error": "no gold calls"})
    names_ok = sorted(c["name"] for c in pred) == sorted(c["name"] for c in target)
    remaining = list(pred)
    ok = len(pred) == len(target)
    for t in target:
        if t in remaining:
            remaining.remove(t)
        else:
            ok = False
    return Grade(float(ok), {"names_ok": names_ok, "n_pred": len(pred)})


# ----------------------------------------------------------------------------- SQL (sqlite, in memory)

def run_sql(context: str, query: str, timeout_s: float = 3.0):
    import sqlite3
    import time

    con = sqlite3.connect(":memory:")
    deadline = time.time() + timeout_s
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
    try:
        con.executescript(context)
        rows = con.execute(query).fetchall()
        return True, rows
    except Exception as e:
        return False, repr(e)[:200]
    finally:
        con.close()


def extract_sql(output: str) -> str:
    text = strip_thinking(output)
    m = re.findall(r"```(?:sql|sqlite)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    sql = m[-1] if m else text
    sql = sql.strip()
    sel = re.search(r"(WITH|SELECT)\b.*", sql, re.DOTALL | re.IGNORECASE)
    sql = sel.group(0) if sel else sql
    return sql.split(";")[0].strip()


def _canon_rows(rows) -> Counter:
    def cell(v):
        if isinstance(v, float):
            return round(v, 4)
        return v
    return Counter(tuple(cell(v) for v in r) for r in rows)


def grade_sql_exec(output: str, gold: dict) -> Grade:
    ok_g, gold_rows = run_sql(gold["context"], gold["sql"])
    if not ok_g:
        return Grade(None, {"error": "gold query failed"})
    pred_sql = extract_sql(output)
    ok_p, pred_rows = run_sql(gold["context"], pred_sql)
    if not ok_p:
        return Grade(0.0, {"error": pred_rows})
    return Grade(float(_canon_rows(pred_rows) == _canon_rows(gold_rows)), {})


# ----------------------------------------------------------------------------- IFEval (official checkers)

def grade_ifeval(output: str, gold: dict) -> Grade:
    """Instruction-level strict accuracy using the official IFEval checkers (vendored)."""
    try:
        from .ifeval_vendor.utils import process_results
    except Exception as e:
        return Grade(None, {"pending": f"ifeval checkers unavailable: {e!r}"[:200]})
    doc = {"key": gold["key"], "prompt": gold["prompt"], "instruction_id_list": gold["instruction_id_list"],
           "kwargs": gold["kwargs"]}
    res = process_results(doc, [strip_thinking(output)])
    inst = res.get("inst_level_strict_acc", [])
    score = float(sum(inst) / len(inst)) if inst else float(res.get("prompt_level_strict_acc", 0))
    return Grade(score, {"prompt_strict": bool(res.get("prompt_level_strict_acc"))})


# ----------------------------------------------------------------------------- judge-graded

def grade_pending_judge(output: str, gold: dict) -> Grade:
    return Grade(None, {"pending": "judge"})


GRADERS: dict[str, Callable[[str, dict], Grade]] = {
    "mc_letter": grade_mc_letter,
    "exact_match": grade_exact_match,
    "squad_f1": grade_squad_f1,
    "numeric": grade_numeric,
    "code_exec": grade_code_exec,
    "label_match": grade_label_match,
    "json_match": grade_json_match,
    "function_call": grade_function_call,
    "sql_exec": grade_sql_exec,
    "judge_reference": grade_pending_judge,
    "ifeval": grade_ifeval,
}


def grade(grader: str, output: str, gold: dict) -> Grade:
    if grader not in GRADERS:
        raise KeyError(f"unknown grader {grader!r}")
    try:
        return GRADERS[grader](output, gold)
    except Exception as e:  # a grader bug must never kill a labelling run
        return Grade(0.0, {"grader_error": repr(e)[:200]})
