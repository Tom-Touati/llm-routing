"""Answer texts and answer embeddings: the second space the answer-space router works in.

Each benchmark question gets one canonical answer text:
  * the dataset's own reference when it has one (SQL, answer spans, summaries, intent names,
    extraction objects, function calls, numbers, the text of the correct multiple-choice option);
  * otherwise (MBPP has only tests, IFEval only checkers) a golden answer written by a heavy
    model, kept only if it passed the dataset's own checks (runs/golden/golden.jsonl).

Answers are used for TRAINING questions only. A new question is placed in answer space by a
map learned from question embeddings (routers/answer_space.py); it never needs an answer.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .io_utils import read_jsonl, repo_path

GOLDEN_PATH = repo_path("runs", "golden", "golden.jsonl")
NEEDS_GOLDEN = {"mbpp", "ifeval"}

_OPT = re.compile(r"^\s*\(?([A-J])[\.\)]\s+(.*\S)\s*$")


def _lit(v):
    """Gold fields were stored as Python literals or their string form; parse when possible."""
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    return v


def mc_option_text(user: str, letter: str) -> str | None:
    for line in user.splitlines():
        m = _OPT.match(line)
        if m and m.group(1) == letter:
            return m.group(2)
    return None


def answer_text(rec: dict, golden: dict[str, str] | None = None) -> str | None:
    """Canonical answer for one benchmark record, or None when there is none."""
    g, src = rec.get("gold", {}), rec["source"]
    if src in NEEDS_GOLDEN:
        return (golden or {}).get(rec["id"])
    if "letter" in g:
        opt = mc_option_text(rec["user"], str(g["letter"]))
        return opt if opt else None
    if "sql" in g:
        return str(g["sql"])
    if "calls" in g:
        calls = _lit(g["calls"])
        return json.dumps(calls, ensure_ascii=False) if not isinstance(calls, str) else calls
    if "object" in g:
        obj = _lit(g["object"])
        return json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj
    if "label" in g:
        return str(g["label"]).replace("_", " ")
    for key in ("references", "answers"):
        if key in g:
            vals = _lit(g[key])
            if isinstance(vals, (list, tuple)):
                vals = [str(v) for v in vals if str(v).strip()]
                if not vals and src == "squad_v2":   # unanswerable by design: the gold behaviour is to abstain
                    return "The passage does not contain the answer, so it cannot be answered."
                return vals[0] if vals else None
            return str(vals) if str(vals).strip() else None
    if "value" in g:
        try:
            v = float(g["value"])
            return f"{v:g}"
        except (TypeError, ValueError):
            return str(g["value"])
    return None


def load_golden(path: Path | None = None) -> dict[str, str]:
    path = Path(path or GOLDEN_PATH)
    if not path.exists():
        return {}
    return {r["prompt_id"]: r["text"] for r in read_jsonl(path) if r.get("passed") and r.get("text")}


def answer_embeddings(ids, records: dict[str, dict], embedder=("BAAI/bge-small-en-v1.5", "fastembed"),
                      golden: dict[str, str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(n, d) unit answer embeddings and an (n,) mask of questions that have an answer.
    Cached per answer text (key = hash of the text), so a golden answer replacing a missing one
    is embedded once and old entries never go stale."""
    from .matrix import embed_cached

    golden = load_golden() if golden is None else golden
    texts = [answer_text(records[i], golden) if i in records else None for i in ids]
    mask = np.array([t is not None for t in texts])
    keys = ["ans:" + hashlib.sha1(t.encode("utf-8")).hexdigest()[:16] for t in texts if t is not None]
    E = None
    if keys:
        Em = embed_cached(keys, [t[:4000] for t in texts if t is not None], *embedder)
        E = np.zeros((len(ids), Em.shape[1]), dtype=np.float32)
        E[mask] = Em
    return (E if E is not None else np.zeros((len(ids), 384), np.float32)), mask


class AnswerStore:
    """Process-wide lookup id -> answer embedding, filled once per run by the lab or test script.
    Routers read from it during fit; at prediction time they never need it."""

    E: dict[str, np.ndarray] = {}

    @classmethod
    def fill(cls, ids, E, mask):
        for i, e, m in zip(ids, E, mask):
            if m:
                cls.E[str(i)] = e

    @classmethod
    def lookup(cls, ids) -> tuple[np.ndarray, np.ndarray]:
        d = next(iter(cls.E.values())).shape[0] if cls.E else 384
        out = np.zeros((len(ids), d), np.float32)
        mask = np.zeros(len(ids), bool)
        for k, i in enumerate(ids):
            e = cls.E.get(str(i))
            if e is not None:
                out[k], mask[k] = e, True
        return out, mask


def _first_value(v):
    """BFCL stores the acceptable values per argument; an example needs one concrete value."""
    if isinstance(v, list):
        vals = [x for x in v if x not in ("", None)]
        return vals[0] if vals else None
    return v


def shot_answer(rec: dict, golden: dict[str, str] | None = None) -> str | None:
    """The reference answer written the way the task asks the model to reply (for few-shot examples).
    None for judge-graded tasks and when there is no verified answer."""
    g, src, grader = rec.get("gold", {}), rec["source"], rec.get("grader")
    if src in NEEDS_GOLDEN:
        return (golden or {}).get(rec["id"])
    if grader == "judge_reference":
        return None
    if grader == "mc_letter":
        return f"Answer: {g['letter']}"
    if grader == "numeric":
        try:
            v = float(g["value"])
            return "Answer: " + (f"{v:.10f}".rstrip("0").rstrip(".") if abs(v) < 1e15 else f"{v:g}")
        except (TypeError, ValueError):
            return None
    if grader == "sql_exec":
        return f"```sql\n{g['sql']}\n```"
    if grader == "function_call":
        calls = _lit(g["calls"])
        if isinstance(calls, str):
            return None
        out = []
        for c in calls:
            bfcl = g.get("bfcl") in (True, "True")
            args = {k: (_first_value(v) if bfcl else v) for k, v in (c.get("arguments") or {}).items()}
            out.append({"name": c["name"], "arguments": {k: v for k, v in args.items() if v is not None}})
        return json.dumps(out, ensure_ascii=False)
    if grader == "json_match":
        obj = _lit(g["object"])
        return json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj
    if grader == "label_match":
        return str(g["label"])
    if grader in ("squad_f1", "exact_match"):
        vals = _lit(g.get("answers"))
        vals = [str(v) for v in (vals if isinstance(vals, (list, tuple)) else [vals]) if str(v).strip()]
        if not vals:
            return "unanswerable" if src == "squad_v2" else None
        return ", ".join(vals) if g.get("require_all") in (True, "True") else vals[0]
    return None
