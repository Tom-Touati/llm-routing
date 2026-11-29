"""Output guard + escalation, simulated on the fresh test with the shipped router (no new generations needed).

  python scripts/guard_sim.py  -> reports/error_analysis/guard.{json,md}

At run time, after the chosen model answers, cheap checks that need no reference answer flag a broken output:
  empty · cut off at the token limit · repetition loop · no answer letter (multiple choice) · no number (maths) ·
  no parseable function call · call names a function that was not offered · invalid JSON · Python that does not
  parse · SQL rejected as a syntax error
On a flag the question is re-sent to a fallback model; the user waits for both answers. Fallbacks compared:
  'next'  the router's next-best model under the same mode;  '4b'  always Qwen3-4B.
Reported per mode: quality and latency without and with the guard, how often it fires, and how often a flag
was a false alarm (the flagged answer was in fact graded correct).
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.arms import load_pool  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency, utility  # noqa: E402
from llm_router.routers.base import QualityRouter  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from hallucination import ABSTAIN, calls_of, content_tokens, tools_of  # noqa: E402

ART = ROOT / "artifacts" / "router"
OUT = ROOT / "reports" / "error_analysis"


def code_block(t: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", t, re.S)
    return m.group(1) if m else t


def check(text: str, finish: str, grader: str, gd: dict, tool_names: set[str] | None, rec: dict | None = None) -> str | None:
    """Gold-free checks only (what a production guard can see)."""
    t = (text or "").strip()
    if not t:
        return "empty"
    if finish == "length":
        return "cut off"
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    w = t.split()
    grams = Counter(tuple(w[i:i + 4]) for i in range(max(0, len(w) - 3)))
    if (lines and Counter(lines).most_common(1)[0][1] >= 4) or (grams and grams.most_common(1)[0][1] >= 6):
        return "repetition"
    gd = gd or {}
    if grader == "mc_letter" and not gd.get("pred"):
        return "no letter"
    if grader == "numeric" and gd.get("pred") is None:
        return "no number"
    if grader == "function_call":
        if not gd.get("n_pred"):
            return "no call"
        if tool_names:
            called = set(re.findall(r'"name"\s*:\s*"([^"]+)"', t))
            if called and not called <= tool_names:
                return "unknown function"
        if rec is not None:
            tools = {x["name"]: x["params"] for x in tools_of(rec.get("system", ""))}
            for c in calls_of(t) or []:
                args = c["arguments"] if isinstance(c["arguments"], dict) else {}
                if c["name"] in tools and tools[c["name"]] and any(k not in tools[c["name"]] for k in args):
                    return "unknown argument"
    if grader == "label_match" and gd.get("pred") is None:
        return "label not in list"
    if grader == "squad_f1" and rec is not None and len(t.split()) <= 30 and not ABSTAIN.search(t):
        toks = content_tokens(t)
        if len(toks) >= 2 and np.mean([w in set(content_tokens(rec["user"])) for w in toks]) < 0.5:
            return "not in passage"
    if grader == "sql_exec" and re.search(r"no such (table|column|function)", str(gd.get("error", "")), re.I):
        return "invented schema"
    if grader == "json_match" and gd.get("parsed") is False:
        return "invalid JSON"
    if grader == "code_exec":
        try:
            ast.parse(code_block(t))
        except SyntaxError:
            return "code syntax"
    if grader == "sql_exec" and re.search(r"syntax error", str(gd.get("error", "")), re.I):
        return "SQL syntax"
    return None


def main():
    meta = json.loads((ART / "router.json").read_text())
    arms = meta["arm_ids"]
    pool = load_pool(arm_ids=arms)
    e = meta.get("embedder") or pool.embedder
    emb = (e["name"], e["backend"]) if isinstance(e, dict) else tuple(e)
    d1, _ = build_router_data(pool, arms, quality_source="auto_only", embedder=emb)
    d2, _ = build_router_data(pool, arms, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=emb)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    s2 = np.array([split[i] for i in d2.ids])
    te, tr2 = np.flatnonzero(s2 == "fresh_test"), np.flatnonzero(s2 == "train")
    ref = np.vstack([d1.emb, d2.emb[tr2]])
    X = d2.emb[te]
    dup = np.zeros(len(X), dtype=bool)
    for s in range(0, len(X), 1024):
        dup[s:s + 1024] = (X[s:s + 1024] @ ref.T).max(1) >= 0.95
    x = d2.subset(te[~dup])
    n, A = len(x), len(arms)
    Q = np.where(np.isfinite(x.Q), x.Q, 0.0)
    L = x.L
    recs = {r["id"]: r for r in read_jsonl(ROOT / "data" / "benchmark_more.jsonl")}
    tools = {}
    for pid, r in recs.items():
        if r["grader"] == "function_call":
            tools[pid] = set(re.findall(r'"name"\s*:\s*"([^"]+)"', r.get("system", "")))
    lab = {}
    ids = set(map(str, x.ids))
    for a in arms:
        for r in read_jsonl(ROOT / "runs" / "labels_more" / f"{a}.jsonl"):
            if r["prompt_id"] in ids:
                lab[(r["prompt_id"], a)] = r
    flag = np.zeros((n, A), dtype=object)
    for j, pid in enumerate(map(str, x.ids)):
        for k, a in enumerate(arms):
            r = lab.get((pid, a))
            flag[j, k] = None if r is None else check(r.get("text", ""), r.get("finish_reason"), recs[pid]["grader"],
                                                       r.get("grade_details"), tools.get(pid), recs[pid])
    router = QualityRouter.load(ART / "router.pkl")
    pred = router.predict(x)
    lat = predicted_latency(pool, arms, x.prompt_tokens, pred.tokens)
    deep_capable = [pool.arm(a).deep_capable for a in arms]
    i = np.arange(n)
    k4 = arms.index("qwen3-4b")
    res = {"n": n, "modes": {}}
    for mode in ("fast", "balanced", "accurate"):
        cfg = ModeConfig(**meta["modes"][mode])
        mask = arm_mask(cfg, arms, deep_capable)
        c = np.asarray(decide(cfg, pred, lat, mask), int)
        # next-best under the same mode: re-decide with the chosen arm masked out
        u = utility(cfg, pred, lat) - 1e-9 * lat
        u = np.where(np.asarray(mask, bool)[None, :], u, -np.inf)
        u[i, c] = -np.inf
        c2 = np.argmax(u, axis=1)
        hcheck = {"unknown argument", "label not in list", "not in passage", "invented schema"}
        for variant, skip in (("all checks", set()), ("strict: no repetition check", {"repetition"} | hcheck),
                              ("strict + hallucination checks", {"repetition"})):
          f = np.array([flag[j, c[j]] is not None and flag[j, c[j]] not in skip for j in range(n)])
          base_q, base_l = Q[i, c], L[i, c]
          row = {"fires": float(f.mean()), "false_alarm": float((f & (base_q >= 1)).sum() / max(1, f.sum())),
                 "causes": dict(Counter(flag[j, c[j]] for j in range(n) if f[j]).most_common()),
                 "no_guard": {"quality": float(base_q.mean()), "latency_s": float(base_l.mean())}}
          for name, alt in (("next", c2), ("4b", np.full(n, k4))):
              alt = np.where(alt == c, k4 if name == "next" else alt, alt)
              q = np.where(f, Q[i, alt], base_q)
              l = np.where(f, base_l + L[i, alt], base_l)
              d = q - base_q
              rng = np.random.default_rng(0)
              bs = [d[rng.integers(0, n, n)].mean() for _ in range(2000)]
              row[f"guard_{name}"] = {"quality": float(q.mean()), "latency_s": float(l.mean()),
                                      "quality_gain": float(d.mean()),
                                      "quality_gain_ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                      "extra_latency_s": float((l - base_l).mean()),
                                      "recovered_on_fired": float((Q[i, alt][f] > base_q[f]).mean()) if f.any() else 0.0}
          res["modes"][f"{mode} ({variant})"] = row
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "guard.json").write_text(json.dumps(res, indent=1, default=str))
    md = ["# Output guard + escalation (fresh test, shipped router)", "",
          f"{n} fresh-test questions. A gold-free check flags broken answers; flagged questions are re-sent to a fallback "
          "model and the user waits for both. See scripts/guard_sim.py.", "",
          "| mode | guard fires | false alarms | without guard | guard → next-best model | guard → Qwen3-4B | quality gain (→ next) |",
          "|---|---|---|---|---|---|---|"]
    for mode, r in res["modes"].items():
        g1, g2 = r["guard_next"], r["guard_4b"]
        md.append(f"| {mode} | {r['fires']:.1%} | {r['false_alarm']:.0%} | {r['no_guard']['quality']:.3f} · {r['no_guard']['latency_s']:.1f} s | "
                  f"{g1['quality']:.3f} · {g1['latency_s']:.1f} s | {g2['quality']:.3f} · {g2['latency_s']:.1f} s | "
                  f"{g1['quality_gain']:+.3f} [{g1['quality_gain_ci'][0]:+.3f}, {g1['quality_gain_ci'][1]:+.3f}] |")
    md += ["", "What the strict + hallucination guard caught (balanced mode): " + ", ".join(f"{k} {v}" for k, v in res["modes"]["balanced (strict + hallucination checks)"]["causes"].items())]
    (OUT / "guard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
