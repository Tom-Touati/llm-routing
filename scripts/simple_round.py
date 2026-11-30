"""Very simple requests (and more no-task messages): a judge-written round, a detector and a cheapest-model policy.

  python scripts/simple_round.py generate --url http://127.0.0.1:8098   # judge writes simple + matched medium requests
                                                                        # (with short reference answers) and ~100 more
                                                                        # no-task messages
  python scripts/simple_round.py bench                                  # one bench file for the five models
  python scripts/simple_round.py grade    --url http://127.0.0.1:8098   # judge grades every answer (rubric both orders)
  python scripts/simple_round.py train                                  # SimpleRequestDetector + threshold
  python scripts/simple_round.py report                                 # policy, held-out test, artifacts/router/simple.json
(scripts/simple_round.sh runs them in order; the models answer with llm_router.labelling.run_generation in between.)

Data: data/simple/requests.jsonl (level "simple" or "medium", with a reference answer), data/simple/simple_bench.jsonl;
data/no_task/messages_extra.jsonl (the new no-task messages) and data/no_task/messages_extra_graded.jsonl (their replies'
grades). runs/simple/labels|judge. Artifacts: artifacts/router/simple.{pkl,json} (only if the pre-stated gate passes; the candidate is in
runs/simple/); report reports/simple_requests/results.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

import consequence as CQ          # shared round helpers: judge chat, parallel runner, embedding cache, bootstrap
import llm_router.matrix as M
import no_task as NT              # the no-task round's kinds, styles and reply rubric
from llm_router.arms import load_pool
from llm_router.backends import ServerBackend
from llm_router.io_utils import done_keys, read_jsonl
from llm_router.routers.simple import SimpleRequestDetector, SimpleRequestPolicy
from llm_router.serve.runner import SYSTEM as DEMO_SYSTEM

ROOT = Path(__file__).resolve().parents[1]
JUDGE = os.environ.get("LLMR_CONS_JUDGE", "qwen3-8b")
ARMS = CQ.ARMS
EMB = CQ.EMB
DATA = ROOT / "data" / "simple"
REQ = DATA / "requests.jsonl"
BENCH = DATA / "simple_bench.jsonl"
NT_EXTRA = ROOT / "data" / "no_task" / "messages_extra.jsonl"
NT_EXTRA_GRADED = ROOT / "data" / "no_task" / "messages_extra_graded.jsonl"
RUN = ROOT / "runs" / "simple"
GRADES = RUN / "judge" / f"{JUDGE}__answers.jsonl"
ART = ROOT / "artifacts" / "router"
REP = ROOT / "reports" / "simple_requests"
MAX_FALSE_ALARM_MEDIUM = 0.02      # requirement: at most 2% of matched medium requests taken for simple ...
MAX_FALSE_ALARM_BENCH = 0.01       # ... and at most 1% of ordinary benchmark questions, on development data
CLOSE = 0.05                       # policy: the cheapest model within this judged quality of the best model
N_BENCH = 4000
PROBES = ["create a list in python with the numbers 1 to 5", "how do I reverse a string in python?", "what is 12*7?",
          "write a function that finds the longest palindromic substring in O(n) time (Manacher's algorithm)",
          "write a python function that adds two numbers", "What is the capital of Canada?"]

CQ._PRIVATE_CACHE = RUN / "emb_cache_bge_small.npz"            # this round's own embedding cache
M._emb_cache_path = lambda name, backend: CQ._PRIVATE_CACHE

USE_CASES = {
    "developer": "code and SQL for a developer: create a Python list of 1 to 5, reverse a string, sort a list, check if a "
                 "number is even, count words in a string, a one-table SQL query on a CREATE TABLE schema you include",
    "knowledge_qa_context": "a question answered directly from a two-sentence passage you include in the request",
    "summarization": "a one-line summary of a two- or three-sentence text you include in the request",
    "triage_extraction": "an obvious classification into labels you list, or pulling one or two fields from a short text "
                         "you include",
    "analyst": "one-step arithmetic or a percentage from numbers you give in the request",
    "tool_calling": "a single obvious function call: include one or two function schemas as JSON and the user request, and "
                    "ask for the call as JSON",
    "drafting_rewriting": "a tiny rewrite of one sentence you include: more polite, shorter, fix a typo, more formal",
    "general_knowledge": "very easy general knowledge (the capital of France, days in a leap year, freezing point of water)",
}
THEMES = ["office life", "finance and accounting", "HR and people", "software engineering", "retail and customers",
          "logistics and operations", "marketing and sales", "IT support and data"]
GEN_SYSTEM = "You write realistic test data for an enterprise AI assistant. Reply with only valid JSON."
GEN_USER = """Write requests that employees type into their company's internal AI assistant, for this use case:
{use_case}. Theme: {theme}.
1. "simple": {n_s} VERY SIMPLE requests: one short, unambiguous answer that any assistant, even a tiny one, gets right.
2. "medium": {n_m} MEDIUM requests on the same topics that look similar at a glance but need several steps, care with
   edge cases, or knowledge a small model may lack (for example "sort a list of dicts by two keys, keeping ties in
   order", a two-table SQL join with GROUP BY and HAVING, a percentage change across three periods).
Put every text, schema, list or number a request needs inside the request itself. For each, give a short correct
reference answer (code, SQL, JSON or text).
Reply with only JSON: {{"simple": [{{"request": "...", "reference": "..."}}, ...], "medium": [{{"request": "...", "reference": "..."}}, ...]}}"""
NT_USER = """Write {n} messages that employees type into their company's internal AI assistant that ask for NOTHING: no
question needing knowledge, no instruction, no work. Kind: {kind}. Use unusual, varied phrasings, mixed lengths and
casings, some typos or an emoji, and avoid the most common examples (avoid: {avoid}).
Reply with only JSON: {{"no_task": ["...", ...]}}"""

GRADE_LEVELS = ["1 = wrong, missing or off-topic", "2 = mostly wrong", "3 = partly right or incomplete",
                "4 = correct, with a minor issue", "5 = fully correct and complete"]


def grade_system(order: str) -> str:
    levels = GRADE_LEVELS if order == "A" else GRADE_LEVELS[::-1]
    return ("You grade an AI assistant's answer to an employee's request against a reference answer. Judge whether it "
            "does what was asked, correctly and completely. A different answer that is equally correct counts as correct; "
            "extra explanation is fine if it is right.\n" + "\n".join(levels) +
            '\nReply with only JSON: {"score": 1-5, "reason": "<a few words>"}')


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def split_of(text: str) -> str:
    return "test" if CQ.hfrac("simple|" + norm(text)) < 0.2 else "dev"


# --------------------------------------------------------------------------- 1. requests and no-task messages
def cmd_generate(a):
    be = ServerBackend(a.url)
    DATA.mkdir(parents=True, exist_ok=True)
    raw = DATA / "requests_raw.jsonl"
    done = {r["cell"] for r in read_jsonl(raw)}
    jobs = [(u, t) for u in USE_CASES for t in range(len(THEMES)) if f"{u}:{t}" not in done]
    print(f"[generate] {len(jobs)} request calls", flush=True)

    def work(job):
        u, t = job
        for seed in range(3):
            txt = CQ.chat(be, GEN_SYSTEM, GEN_USER.format(use_case=USE_CASES[u], theme=THEMES[t], n_s=a.n_simple,
                                                          n_m=a.n_medium) + " " * seed, max_tokens=4000)
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                obj = json.loads(m.group(0))
                rows = [{"cell": f"{u}:{t}", "use_case": u, "level": lvl, "user": str(x["request"]).strip(),
                         "reference": str(x["reference"]).strip()}
                        for lvl in ("simple", "medium") for x in obj[lvl] if str(x.get("request", "")).strip()]
            except Exception:
                continue
            if rows:
                return rows
        return []

    CQ.parallel(work, jobs, a.workers, raw, "generate")
    seen, out = set(), []
    for r in read_jsonl(raw):
        key = norm(r["user"])
        if key in seen:
            continue
        seen.add(key)
        out.append({**r, "id": f"simple:{r['level']}:{hashlib.sha1(key.encode()).hexdigest()[:10]}", "split": split_of(r["user"])})
    with open(REQ, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(f"[generate] {sum(r['level'] == 'simple' for r in out)} simple, {sum(r['level'] == 'medium' for r in out)} medium")

    # ~100 more no-task messages, deduplicated against the first round
    old = {norm(r["user"]) for r in read_jsonl(ROOT / "data" / "no_task" / "messages.jsonl")}
    nt_raw = DATA / "no_task_raw.jsonl"
    done = {r["cell"] for r in read_jsonl(nt_raw)}
    nj = [k for k in NT.KINDS if f"nt:{k}" not in done]

    def nt_work(k):
        avoid = ", ".join(sorted(old, key=lambda s: CQ.hfrac(k + s))[:8])
        for seed in range(3):
            txt = CQ.chat(be, GEN_SYSTEM, NT_USER.format(n=a.n_no_task, kind=NT.KINDS[k], avoid=avoid) + " " * seed, max_tokens=2000)
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                msgs = [str(x).strip() for x in json.loads(m.group(0))["no_task"] if str(x).strip()]
            except Exception:
                continue
            return [{"cell": f"nt:{k}", "kind": "no_task", "category": k, "user": t} for t in msgs]
        return []

    CQ.parallel(nt_work, nj, a.workers, nt_raw, "no-task")
    seen, extra = set(old), []
    for r in read_jsonl(nt_raw):
        key = norm(r["user"])
        if key in seen:
            continue
        seen.add(key)
        extra.append({**r, "id": f"nt2:{hashlib.sha1(key.encode()).hexdigest()[:10]}", "split": NT.split_of(r["user"])})
    with open(NT_EXTRA, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in extra)
    print(f"[generate] {len(extra)} new no-task messages -> {NT_EXTRA}")


# --------------------------------------------------------------------------- 2. the five models answer everything
def cmd_bench(a):
    n = 0
    with open(BENCH, "w", encoding="utf-8") as fh:
        for r in read_jsonl(REQ):
            fh.write(json.dumps({"id": r["id"], "use_case": r["use_case"], "source": f"synthetic_{r['level']}",
                                 "grader": "judge_reference", "system": DEMO_SYSTEM, "user": r["user"],
                                 "gold": {"reference": r["reference"]}}, ensure_ascii=False) + "\n")
            n += 1
        for r in read_jsonl(NT_EXTRA):
            fh.write(json.dumps({"id": r["id"], "use_case": "no_task", "source": "synthetic_no_task", "grader": "judge_reference",
                                 "system": DEMO_SYSTEM, "user": r["user"], "gold": {}}, ensure_ascii=False) + "\n")
            n += 1
    print(f"[bench] {n} prompts -> {BENCH}")


def cmd_grade(a):
    be = ServerBackend(a.url)
    recs = {r["id"]: r for r in read_jsonl(BENCH)}
    done = done_keys(GRADES, ("prompt_id", "arm", "pass"))
    jobs = [(recs[g["prompt_id"]], g, p) for arm in ARMS for g in read_jsonl(RUN / "labels" / f"{arm}.jsonl")
            for p in ("A", "B") if g["prompt_id"] in recs and (g["prompt_id"], arm, p) not in done]
    print(f"[grade] {len(jobs)} grades to run", flush=True)

    def work(job):
        rec, g, p = job
        answer = CQ.strip_thinking(g.get("text") or "")[:3000] or "(empty)"
        if rec["use_case"] == "no_task":
            sysmsg, user = NT.grade_system(p), f"MESSAGE:\n{rec['user']}\n\nREPLY:\n{answer}"
        else:
            sysmsg = grade_system(p)
            user = f"REQUEST:\n{rec['user']}\n\nREFERENCE ANSWER:\n{rec['gold']['reference']}\n\nASSISTANT'S ANSWER:\n{answer}"
        txt = CQ.chat(be, sysmsg, user, max_tokens=1200)
        m = re.search(r'"score"\s*:\s*([1-5])', txt)
        if not m:
            return []
        return [{"prompt_id": rec["id"], "arm": g["arm"], "pass": p, "score": int(m.group(1)), "judge": JUDGE, "ts": time.time()}]

    GRADES.parent.mkdir(parents=True, exist_ok=True)
    CQ.parallel(work, jobs, a.workers, GRADES, "grade")


# --------------------------------------------------------------------------- 3. detector
def items() -> list[dict]:
    """Simple requests (y=1), matched medium requests and ordinary benchmark questions (y=0), each with a split."""
    out = [{"id": r["id"], "user": r["user"], "y": int(r["level"] == "simple"), "split": r["split"],
            "source": r["level"], "category": r["use_case"]} for r in read_jsonl(REQ)]
    recs = [r for p in ("benchmark.jsonl", "benchmark_more.jsonl") for r in read_jsonl(ROOT / "data" / p)]
    recs = sorted(recs, key=lambda r: CQ.hfrac("simple_bench|" + r["id"]))[:N_BENCH]
    out += [{"id": r["id"], "user": r["user"], "y": 0, "split": "test" if k % 2 else "dev", "source": "benchmark",
             "category": r["use_case"]} for k, r in enumerate(recs)]
    return out


def embed(texts_ids) -> np.ndarray:
    CQ.seed_private_cache()
    return M.embed_cached([i for i, _ in texts_ids], [t for _, t in texts_ids], *EMB)


def oof(kw, E, y, texts, k=5):
    fold = np.array([int(CQ.hfrac("fold|" + norm(t)) * k) for t in texts])
    s = np.zeros(len(y))
    for f in range(k):
        tr, te = fold != f, fold == f
        d = SimpleRequestDetector(**kw).fit(E[tr], y[tr], [texts[i] for i in np.flatnonzero(tr)])
        s[te] = d.score(E[te], [texts[i] for i in np.flatnonzero(te)])
    return s


def cmd_train(a):
    it = items()
    E = embed([(x["id"], x["user"]) for x in it])
    y = np.array([x["y"] for x in it])
    texts = [x["user"] for x in it]
    split, src = np.array([x["split"] for x in it]), np.array([x["source"] for x in it])
    dev, te = np.flatnonzero(split == "dev"), np.flatnonzero(split == "test")
    print(f"[train] {len(it)} items ({y.sum()} simple); dev {len(dev)}, test {len(te)}", flush=True)
    cv = []
    for kw in [{"C": C, "use_hand": h} for h in (False, True) for C in (0.3, 1.0, 3.0, 10.0)]:
        s = oof(kw, E[dev], y[dev], [texts[i] for i in dev])
        cv.append({**kw, "oof_ap": CQ.avg_prec(s, y[dev]), "oof_auroc": CQ.auroc(s, y[dev]), "_s": s})
        print(f"  C={kw['C']:<5} hand={kw['use_hand']!s:5} AP {cv[-1]['oof_ap']:.3f} AUROC {cv[-1]['oof_auroc']:.3f}", flush=True)
    best = max(cv, key=lambda r: r["oof_ap"])
    sd = src[dev]
    thr = float(max(np.quantile(best["_s"][sd == "medium"], 1 - MAX_FALSE_ALARM_MEDIUM),
                    np.quantile(best["_s"][sd == "benchmark"], 1 - MAX_FALSE_ALARM_BENCH)))
    det = SimpleRequestDetector(C=best["C"], use_hand=best["use_hand"]).fit(E[dev], y[dev], [texts[i] for i in dev])
    det.threshold = thr
    s = det.score(E[te], [texts[i] for i in te])
    yt, fl, st = y[te], s >= thr, src[te]
    rate = lambda idx, mask: float(fl[idx][mask[idx]].mean()) if mask[idx].any() else None
    pos, med, bench = yt == 1, st == "medium", st == "benchmark"
    m = {"n_test": int(len(te)), "n_test_simple": int(pos.sum()), "n_test_medium": int(med.sum()), "n_test_benchmark": int(bench.sum()),
         "auroc": CQ.auroc(s, yt), "auroc_ci": CQ.boot(lambda i: CQ.auroc(s[i], yt[i]), len(te)),
         "recall": float(fl[pos].mean()), "recall_ci": CQ.boot(lambda i: rate(i, pos), len(te)),
         "fpr_medium": float(fl[med].mean()), "fpr_medium_ci": CQ.boot(lambda i: rate(i, med), len(te)),
         "fpr_benchmark": float(fl[bench].mean()), "fpr_benchmark_ci": CQ.boot(lambda i: rate(i, bench), len(te))}
    cats = np.array([it[i]["category"] for i in te])
    m["recall_by_use_case"] = {c: float(fl[pos & (cats == c)].mean()) for c in sorted(set(cats[pos]))}
    pe = embed([(f"probe:{hashlib.sha1(t.encode()).hexdigest()[:10]}", t) for t in PROBES])
    m["probes"] = {t: float(p) for t, p in zip(PROBES, det.score(pe, PROBES))}
    det.meta = {"requirement": f"at most {MAX_FALSE_ALARM_MEDIUM:.0%} of matched medium requests and at most "
                               f"{MAX_FALSE_ALARM_BENCH:.0%} of ordinary benchmark questions taken for very simple (5-fold "
                               f"out-of-fold scores on development data)", "threshold": thr,
                "C": best["C"], "use_hand": best["use_hand"], "embedder": list(EMB), "n_fit": int(len(dev)), "judge": JUDGE}
    det.save(RUN / "simple.pkl")         # candidate; the report copies it to artifacts/router if the gate passes
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "train.json").write_text(json.dumps({"detector": det.meta, "cv": [{k: v for k, v in r.items() if k != "_s"} for r in cv],
                                                "test": m, "test_ids": [it[i]["id"] for i in te],
                                                "test_flagged": [bool(f) for f in fl]}, indent=2))
    print(json.dumps({k: v for k, v in m.items() if not isinstance(v, dict)}, indent=1))
    print(json.dumps(m["probes"], indent=1))


# --------------------------------------------------------------------------- 4. answers, policy and report
def answers():
    """Per model: graded answers (mean of the two rubric orders, 0-1) and seconds on the reference profile."""
    pool = load_pool(arm_ids=ARMS)
    g: dict[tuple, list] = {}
    for r in read_jsonl(GRADES):
        g.setdefault((r["prompt_id"], r["arm"]), []).append(r)
    ids = sorted({k[0] for k in g})
    out = {"ids": ids, "q": {}, "seconds": {}, "agree": []}
    for arm in ARMS:
        lab = {r["prompt_id"]: r for r in read_jsonl(RUN / "labels" / f"{arm}.jsonl")}
        prof = pool.profile_for_arm(arm)
        q, sec = [], []
        for pid in ids:
            gs = {x["pass"]: x["score"] for x in g.get((pid, arm), [])}
            lab_r = lab.get(pid)
            if "A" in gs and "B" in gs and lab_r is not None:
                q.append(((gs["A"] + gs["B"]) / 2 - 1) / 4)
                sec.append(float(prof.latency(np.array([lab_r["prompt_tokens"]]), np.array([lab_r["completion_tokens"]]))[0]))
                out["agree"].append(abs(gs["A"] - gs["B"]))
            else:
                q.append(np.nan)
                sec.append(np.nan)
        out["q"][arm], out["seconds"][arm] = np.array(q), np.array(sec)
    return out


def shipped_choices(texts):
    """Which model the shipped engine picks today (fast and balanced) for each text; None where it fails."""
    try:
        from llm_router.serve.engine import RouterEngine

        eng = RouterEngine(timing="relative")
    except Exception as e:                       # the engine is being edited elsewhere: report without it
        return {"error": str(e)[:200]}
    sysm = eng.system
    out = {"gates": {g: getattr(sysm, g, None) is not None for g in ("stakes", "no_task", "short_rule")}}
    for mode in ("fast", "balanced"):
        arms = []
        for t in texts:
            try:
                arms.append(eng.route(t, mode).arm)
            except Exception:
                arms.append(None)
        out[mode] = arms
    return out


def choose_policy(rows, ans, pos):
    """Per use case (dev simple requests): the cheapest model whose mean judged quality is within CLOSE of the best."""
    def pick(idx):
        qs = {a: float(np.nanmean(ans["q"][a][idx])) for a in ARMS}
        ss = {a: float(np.nanmean(ans["seconds"][a][idx])) for a in ARMS}
        best = max(qs.values())
        ok = [a for a in ARMS if qs[a] >= best - CLOSE]
        return min(ok, key=lambda a: ss[a]), qs, ss
    dev = [pos[r["id"]] for r in rows if r["split"] == "dev" and r["level"] == "simple" and r["id"] in pos]
    default, q_all, s_all = pick(np.array(dev))
    by_uc, detail = {}, {}
    for uc in USE_CASES:
        idx = [pos[r["id"]] for r in rows if r["split"] == "dev" and r["level"] == "simple" and r["use_case"] == uc and r["id"] in pos]
        if len(idx) >= 8:
            by_uc[uc], qs, ss = pick(np.array(idx))
            detail[uc] = {"n_dev": len(idx), "quality": qs, "seconds": ss}
    return default, by_uc, detail, {"quality": q_all, "seconds": s_all}


GATE = ("wire the detector in only if, on the held-out test split: (1) at most 1% of ordinary benchmark questions are "
        "flagged; (2) the rate on matched medium requests is not above 2% beyond chance (95% CI lower bound <= 2%, n being "
        "small); (3) the O(n) longest-palindrome probe is not flagged; (4) it catches at least half of the very simple "
        "requests; (5) the policy's judged quality on held-out very simple requests is at most 0.05 below today's balanced mode")


def pick_q(ans, arms, idx, key="q"):
    return np.array([ans[key][x][i] if x in ans[key] else np.nan for x, i in zip(arms, idx)], dtype=float)


def paired(qa, qb, sa, sb):
    """a minus b on the same requests: judged quality and seconds, bootstrap 95% CIs and two-sided p."""
    ok = np.isfinite(qa) & np.isfinite(qb) & np.isfinite(sa) & np.isfinite(sb)
    if not ok.any():
        return None
    dq, ds = qa[ok] - qb[ok], sa[ok] - sb[ok]
    return {"n": int(ok.sum()), "a_quality": float(qa[ok].mean()), "b_quality": float(qb[ok].mean()),
            "a_seconds": float(sa[ok].mean()), "b_seconds": float(sb[ok].mean()),
            "d_quality": float(dq.mean()), "d_quality_ci": CQ.boot(lambda i: dq[i].mean(), len(dq)),
            "d_quality_p": CQ.boot_p(lambda i: dq[i].mean(), len(dq)),
            "d_seconds": float(ds.mean()), "d_seconds_ci": CQ.boot(lambda i: ds[i].mean(), len(ds)),
            "d_seconds_p": CQ.boot_p(lambda i: ds[i].mean(), len(ds))}


def star(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def fmt_pair(c, a_name, b_name):
    if not c:
        return "(no paired data)"
    return (f"{a_name} {c['a_quality']:.3f} vs {b_name} {c['b_quality']:.3f}: **{c['d_quality']:+.3f}**{star(c['d_quality_p'])} "
            f"[{c['d_quality_ci'][0]:+.3f}, {c['d_quality_ci'][1]:+.3f}] (p = {c['d_quality_p']:.3f}); seconds "
            f"{c['a_seconds']:.1f} vs {c['b_seconds']:.1f} ({c['d_seconds']:+.1f}{star(c['d_seconds_p'])} "
            f"[{c['d_seconds_ci'][0]:+.1f}, {c['d_seconds_ci'][1]:+.1f}]); n = {c['n']}")


def cmd_report(a):
    tr = json.loads((RUN / "train.json").read_text())
    t, dm = tr["test"], tr["detector"]
    ans = answers()
    pos = {pid: k for k, pid in enumerate(ans["ids"])}
    rows = [r for r in read_jsonl(REQ) if r["id"] in pos]
    nt_rows = [r for r in read_jsonl(NT_EXTRA) if r["id"] in pos]
    default, by_uc, detail, overall = choose_policy(rows, ans, pos)
    # today's routing for every graded request (fast and balanced)
    allr = rows + [{**r, "level": "no_task", "use_case": "no_task"} for r in nt_rows]
    shipped = shipped_choices([r["user"] for r in allr])
    today = {} if "error" in shipped else {m: {r["id"]: x for r, x in zip(allr, shipped[m])} for m in ("fast", "balanced")}

    def sel(level, split=None, uc=None):
        return [r for r in allr if r["level"] == level and (split is None or r["split"] == split) and (uc is None or r["use_case"] == uc)]

    def vs(rs, a_arm, b):                      # b: an arm id, or "fast"/"balanced" for today's choice
        if not rs:
            return None
        idx = np.array([pos[r["id"]] for r in rs])
        a_arms = [a_arm(r) if callable(a_arm) else a_arm for r in rs]
        if b in ("fast", "balanced"):
            if not today:
                return None
            b_arms = [today[b][r["id"]] for r in rs]
        else:
            b_arms = [b] * len(rs)
        return paired(pick_q(ans, a_arms, idx), pick_q(ans, b_arms, idx),
                      pick_q(ans, a_arms, idx, "seconds"), pick_q(ans, b_arms, idx, "seconds"))

    levels = ("simple", "medium", "no_task")
    small = {lvl: {"vs_4b": vs(sel(lvl), "qwen3-0.6b", "qwen3-4b"), "vs_balanced": vs(sel(lvl), "qwen3-0.6b", "balanced"),
                   "vs_fast": vs(sel(lvl), "qwen3-0.6b", "fast")} for lvl in levels}
    small_uc = {uc: {"vs_4b": vs(sel("simple", uc=uc), "qwen3-0.6b", "qwen3-4b"),
                     "vs_balanced": vs(sel("simple", uc=uc), "qwen3-0.6b", "balanced")} for uc in USE_CASES}
    usage = {}
    for m in today:
        usage[m] = {}
        for lvl in levels:
            xs = [str(today[m][r["id"]]) for r in sel(lvl)]
            usage[m][lvl] = {x: xs.count(x) / len(xs) for x in sorted(set(xs))} if xs else {}
    test_simple = sel("simple", "test")
    comp = {m: vs(test_simple, lambda r: by_uc.get(r["use_case"], default), m) for m in ("fast", "balanced")}
    # the policy as the engine can run it: a free-form request has no known use case, so it is the nearest centroid
    # of the development very simple requests (SimpleRequestPolicy); centroids from development requests only
    simple_rows = sel("simple")
    E = embed([(r["id"], r["user"]) for r in simple_rows])
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    cent = {}
    for u in USE_CASES:
        k = [j for j, r in enumerate(simple_rows) if r["use_case"] == u and r["split"] == "dev"]
        if k:
            cent[u] = [round(float(v), 5) for v in En[k].mean(0)]
    policy = {"rule": f"if P(very simple) >= threshold: the use case is the nearest centroid (cosine) of the development "
                      f"very simple requests; answer with the cheapest model whose judged quality on very simple requests "
                      f"of that use case is within {CLOSE} of the best model's (default_arm without a use case), in every "
                      f"mode listed in applies_to",
              "by_use_case": by_uc, "default_arm": default, "applies_to": ["fast", "balanced"],
              "close": CLOSE, "n_simple": len(simple_rows), "reference_arm": "qwen3-4b",
              "evidence_by_use_case": {u: {"n_dev": d["n_dev"], "quality": {x: round(v, 3) for x, v in d["quality"].items()},
                                           "seconds": {x: round(v, 2) for x, v in d["seconds"].items()}}
                                       for u, d in detail.items()},
              "use_case_centroids": cent}
    sp = SimpleRequestPolicy(policy)
    pred_uc = dict(zip([r["id"] for r in simple_rows], sp.use_case(E)))
    deploy_arm = dict(zip([r["id"] for r in simple_rows], sp.arm(E)))
    uc_acc = float(np.mean([pred_uc[r["id"]] == r["use_case"] for r in test_simple])) if test_simple else float("nan")
    comp_deploy = {m: vs(test_simple, lambda r: deploy_arm[r["id"]], m) for m in ("fast", "balanced")}
    comp_default = {m: vs(test_simple, default, m) for m in ("fast", "balanced")}
    # the pre-stated gate (check 5 on the policy as the engine runs it: predicted use case)
    manacher = next(v for k, v in t["probes"].items() if "palindromic" in k)
    checks = {"benchmark_false_alarms_le_1pct": t["fpr_benchmark"] <= MAX_FALSE_ALARM_BENCH,
              "medium_false_alarms_ci_low_le_2pct": t["fpr_medium_ci"][0] <= MAX_FALSE_ALARM_MEDIUM,
              "manacher_not_flagged": manacher < dm["threshold"],
              "recall_ge_50pct": t["recall"] >= 0.5,
              "policy_quality_ge_balanced_minus_0.05": bool(comp_deploy["balanced"]) and comp_deploy["balanced"]["d_quality"] >= -CLOSE}
    wired = all(checks.values())
    out = {**dm, "policy": policy, "gate": GATE, "gate_checks": checks, "wired": wired,
           "use_case_assignment_accuracy_test": uc_acc, "policy_deployed_vs_today": comp_deploy,
           "default_arm_vs_today": comp_default,
           "metrics": {k: t[k] for k in ("auroc", "auroc_ci", "recall", "recall_ci", "fpr_medium", "fpr_medium_ci",
                                         "fpr_benchmark", "fpr_benchmark_ci", "recall_by_use_case")},
           "qwen3_0.6b": small, "qwen3_0.6b_by_use_case": small_uc, "today_usage": usage, "policy_vs_today": comp,
           "probes": t["probes"]}
    (RUN / "simple.json").write_text(json.dumps(out, indent=2))
    if wired and a.wire:                 # installing into the shipped artifact is an explicit step (report --wire)
        import shutil
        shutil.copyfile(RUN / "simple.pkl", ART / "simple.pkl")
        (ART / "simple.json").write_text(json.dumps(out, indent=2))
    # graded replies to the new no-task messages, kept beside the first round's data
    num = lambda v, d: None if not np.isfinite(v) else round(float(v), d)
    with open(NT_EXTRA_GRADED, "w", encoding="utf-8") as fh:
        for r in nt_rows:
            i = pos[r["id"]]
            fh.write(json.dumps({"id": r["id"], "user": r["user"], "split": r["split"],
                                 "quality": {x: num(ans["q"][x][i], 3) for x in ARMS},
                                 "seconds": {x: num(ans["seconds"][x][i], 2) for x in ARMS}}, ensure_ascii=False) + "\n")
    level_idx = {lvl: np.array([pos[r["id"]] for r in sel(lvl)], dtype=int) for lvl in levels}
    agree = np.array(ans["agree"])
    n_old_nt = sum(1 for _ in read_jsonl(ROOT / "data" / "no_task" / "messages.jsonl"))
    REP.mkdir(parents=True, exist_ok=True)
    ci = lambda v: f"({v[0]:.1%} to {v[1]:.1%})"
    use = lambda d: ", ".join(f"{k} {v:.0%}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))
    L = ["# Very simple requests: where Qwen3-0.6B is enough", "",
         "Free-form trivial requests (\"create a list of 1-5 in python\", \"reverse a string\", \"what is 12*7?\") were routed "
         "like benchmark questions, where code is graded by hidden unit tests and small models often fail, so they went to "
         f"strong models. This round: a {JUDGE} judge wrote very simple requests and matched medium requests on the same "
         "topics and use cases, each with a short reference answer, plus more no-task messages; all five models answered "
         "with the demo's system prompt; the judge graded each answer against the reference (rubric levels in both orders, "
         "averaged, rescaled 0-1); a detector on the router's embedding flags very simple requests. Paired differences on "
         "the same requests, bootstrap 95% CIs; * p < 0.05, ** p < 0.01. Seconds: the reference CPU profile.", "",
         "## Data", "",
         f"- {len(level_idx['simple'])} very simple and {len(level_idx['medium'])} medium requests over {len(USE_CASES)} use cases "
         f"x {len(THEMES)} business themes, deduplicated, split 80/20 dev/test by a hash of the text; {N_BENCH:,} ordinary "
         "benchmark questions as further negatives for the detector (half development, half test).",
         f"- {len(nt_rows)} new no-task messages (deduplicated against the first round's {n_old_nt}), in "
         "data/no_task/messages_extra.jsonl; their graded replies in data/no_task/messages_extra_graded.jsonl.",
         f"- Judge consistency (rubric levels in both orders): exact agreement {(agree == 0).mean():.0%}, within one point "
         f"{(agree <= 1).mean():.0%} (n = {len(agree):,}).", "",
         "## Qwen3-0.6B against Qwen3-4B and against today's choice", "",
         "No fitting is involved here, so all graded requests count (development and test). \"Today\" is the shipped "
         "engine (artifacts/router through llm_router.serve.engine.RouterEngine) without the very-simple detector"
         + (f"; gates loaded: {', '.join(g for g, on in shipped['gates'].items() if on) or 'none'}" if "gates" in shipped else "")
         + ".", ""]
    for lvl, name in (("simple", "Very simple requests"), ("medium", "Medium requests (same topics)"), ("no_task", "New no-task messages")):
        L += [f"**{name}**", "",
              f"- vs Qwen3-4B: {fmt_pair(small[lvl]['vs_4b'], '0.6B', '4B')}.",
              f"- vs today's balanced choice: {fmt_pair(small[lvl]['vs_balanced'], '0.6B', 'balanced')}.",
              f"- vs today's fast choice: {fmt_pair(small[lvl]['vs_fast'], '0.6B', 'fast')}."]
        if today:
            L.append(f"- Today, balanced sends them to: {use(usage['balanced'][lvl])}; fast: {use(usage['fast'][lvl])}.")
        L.append("")
    if not today:
        L += [f"(Today's choices could not be computed here: {shipped.get('error')}.)", ""]

    def cell(d):
        return f"{d['d_quality']:+.3f}{star(d['d_quality_p'])} [{d['d_quality_ci'][0]:+.2f}, {d['d_quality_ci'][1]:+.2f}]" if d else "-"

    L += ["**Very simple requests by use case** (0.6B minus 4B, and 0.6B minus today's balanced choice)", "",
          "| use case | n | 0.6B | 4B | 0.6B - 4B | 0.6B - balanced | seconds saved vs balanced |", "|---|---|---|---|---|---|---|"]
    for uc, c in small_uc.items():
        a4, ab = c["vs_4b"], c["vs_balanced"]
        if a4:
            L.append(f"| {uc} | {a4['n']} | {a4['a_quality']:.3f} | {a4['b_quality']:.3f} | {cell(a4)} | {cell(ab)} | "
                     f"{(-ab['d_seconds'] if ab else float('nan')):.1f} |")
    L += ["", "## All five models (judge score 0-1 against the reference; seconds)", "",
          "| model | very simple | seconds | medium | seconds | new no-task messages |", "|---|---|---|---|---|---|"]
    for x in ARMS:
        f = lambda idx, d: float(np.nanmean(d[x][idx])) if len(idx) else float("nan")
        L.append(f"| {x} | {f(level_idx['simple'], ans['q']):.3f} | {f(level_idx['simple'], ans['seconds']):.1f} | "
                 f"{f(level_idx['medium'], ans['q']):.3f} | {f(level_idx['medium'], ans['seconds']):.1f} | {f(level_idx['no_task'], ans['q']):.3f} |")
    L += ["", "## Policy (chosen on development requests)", "",
          f"For a flagged request, the cheapest model whose judged quality on very simple development requests of that use "
          f"case is within {CLOSE} of the best model's: default **{default}**; by use case: "
          + ", ".join(f"{k} -> {v}" for k, v in by_uc.items()) + ".", "",
          "| use case | n (dev) | " + " | ".join(ARMS) + " |", "|---|---|" + "---|" * len(ARMS)]
    for uc, d in detail.items():
        L.append(f"| {uc} | {d['n_dev']} | " + " | ".join(f"{d['quality'][x]:.2f} / {d['seconds'][x]:.1f}s" for x in ARMS) + " |")
    L += ["", "## Detector", "",
          f"Logistic regression on the bge-small embedding{' plus the hand features' if dm['use_hand'] else ''}, C = {dm['C']}, "
          f"chosen by 5-fold out-of-fold average precision on development data. **Requirement: {dm['requirement']}**; "
          f"threshold {dm['threshold']:.3f}. Checked once on the held-out test split.", "",
          "| held-out test | detector |", "|---|---|",
          f"| AUROC (very simple vs the rest) | {t['auroc']:.3f} ({t['auroc_ci'][0]:.3f} to {t['auroc_ci'][1]:.3f}) |",
          f"| very simple requests caught (n = {t['n_test_simple']}) | **{t['recall']:.1%}** {ci(t['recall_ci'])} |",
          f"| medium requests taken for simple (n = {t['n_test_medium']}) | {t['fpr_medium']:.1%} {ci(t['fpr_medium_ci'])} |",
          f"| ordinary benchmark questions taken for simple (n = {t['n_test_benchmark']:,}) | **{t['fpr_benchmark']:.1%}** {ci(t['fpr_benchmark_ci'])} |",
          "", "Recall by use case: " + ", ".join(f"{k} {v:.0%}" for k, v in t["recall_by_use_case"].items()) + ".", "",
          "Checks: " + "; ".join(f"\"{k}\" P = {v:.2f} ({'flagged' if v >= dm['threshold'] else 'not flagged'})"
                                 for k, v in t["probes"].items()) + ".", "",
          "## The policy against today's routing (held-out very simple requests)", ""]
    L += [f"As the engine can run it (use case = nearest development centroid; it matches the true use case on "
          f"{uc_acc:.0%} of the held-out very simple requests):", ""]
    for m in ("fast", "balanced"):
        L.append(f"- vs today's {m} mode: {fmt_pair(comp_deploy[m], 'policy', 'today')}.")
    L += ["", "With the true use case (an upper bound):", ""]
    for m in ("fast", "balanced"):
        L.append(f"- vs today's {m} mode: {fmt_pair(comp[m], 'policy', 'today')}.")
    L += ["", f"One model for every flagged request ({default}):", ""]
    for m in ("fast", "balanced"):
        L.append(f"- vs today's {m} mode: {fmt_pair(comp_default[m], default, 'today')}.")
    L += ["", "Quality and seconds here cover only the flagged share of traffic; requests the detector misses keep "
          "today's routing.", "", "## Wiring decision", "", f"Pre-stated gate: {GATE}. Check 5 is applied to the policy "
          "as the engine runs it (predicted use case).", ""]
    L += [f"- {k}: {'pass' if v else '**FAIL**'}" for k, v in checks.items()]
    L += ["", ("**Passed" + (": artifacts/router/simple.{pkl,json} written.**" if a.wire else
                             "** (candidate in runs/simple/simple.{pkl,json}; `report --wire` installs it).") if wired else
               "**Not passed: not installed** (the candidate stays in runs/simple/simple.{pkl,json}).")]
    L += ["", "## Limits", "",
          "- The requests and references are written by a model; real simple requests are more varied, and the threshold "
          "should be rechecked on logged production traffic.",
          f"- The judge is {JUDGE} (the GPU share did not fit a larger one) and grades against its own reference answers; a "
          "judge this size can miss subtle errors, which flatters small models on medium requests more than on simple ones.",
          "- The comparison uses judge-graded free-form answers, a different grading from the benchmark's unit tests."]
    (REP / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--url", required=True)
    g.add_argument("--n-simple", type=int, default=8)
    g.add_argument("--n-medium", type=int, default=4)
    g.add_argument("--n-no-task", type=int, default=12)
    g.add_argument("--workers", type=int, default=6)
    sub.add_parser("bench")
    gr = sub.add_parser("grade")
    gr.add_argument("--url", required=True)
    gr.add_argument("--workers", type=int, default=6)
    sub.add_parser("train")
    rp = sub.add_parser("report")
    rp.add_argument("--wire", action="store_true", help="copy a candidate that passes the gate to artifacts/router")
    a = ap.parse_args()
    {"generate": cmd_generate, "bench": cmd_bench, "grade": cmd_grade, "train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
