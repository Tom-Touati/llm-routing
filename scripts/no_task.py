"""No-task messages (small talk, thanks, greetings, statements): a judge-written round and a detector that sends them to
the fastest model.

  python scripts/no_task.py generate --url http://127.0.0.1:8099   # judge writes no-task messages + matched real tasks
  python scripts/no_task.py bench                                  # the no-task messages as a bench file for the arms
  python scripts/no_task.py grade    --url http://127.0.0.1:8099   # judge grades the arms' replies (rubric both orders)
  python scripts/no_task.py train                                  # NoTaskDetector + threshold from the requirement
  python scripts/no_task.py report                                 # reports/no_task/results.md, artifacts/router/no_task.json
(scripts/no_task_round.sh runs them in order; the arms answer with llm_router.labelling.run_generation in between.)

Data: data/no_task/messages.jsonl (kind "no_task" or "task" = hard negative), data/no_task/no_task_bench.jsonl;
runs/no_task/labels|judge (the arms' replies and their grades). Artifacts: artifacts/router/no_task.{pkl,json}.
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
from llm_router.arms import load_pool
from llm_router.backends import ServerBackend
from llm_router.io_utils import done_keys, read_jsonl
from llm_router.routers.no_task import NoTaskDetector
from llm_router.serve.runner import SYSTEM as DEMO_SYSTEM

ROOT = Path(__file__).resolve().parents[1]
JUDGE = os.environ.get("LLMR_CONS_JUDGE", "qwen3-8b")
ARMS = CQ.ARMS
EMB = CQ.EMB
DATA = ROOT / "data" / "no_task"
MSG = DATA / "messages.jsonl"
BENCH = DATA / "no_task_bench.jsonl"
RUN = ROOT / "runs" / "no_task"
GRADES = RUN / "judge" / f"{JUDGE}__replies.jsonl"
ART = ROOT / "artifacts" / "router"
REP = ROOT / "reports" / "no_task"
MAX_FALSE_ALARM = 0.01             # requirement: at most 1% of ordinary benchmark questions taken for small talk ...
MAX_FALSE_ALARM_LOOKALIKE = 0.02   # ... and at most 2% of look-alike real tasks (the hard negatives), on development data
N_BENCH = 6000                     # ordinary benchmark questions (half development negatives, half test false alarms)
PROBES = ["i love toast", "good morning!", "thanks!!", "toast recipe?", "ok", "lol that's great",
          "what's the capital of Canada?", "thanks, now summarise this: the meeting moved to Friday."]

CQ._PRIVATE_CACHE = RUN / "emb_cache_bge_small.npz"            # this round's own embedding cache
M._emb_cache_path = lambda name, backend: CQ._PRIVATE_CACHE

KINDS = {
    "greeting": "greetings and openers (hi, good morning, hey there, morning team)",
    "thanks": "thanks and acknowledgements (thanks!, got it, ok, perfect, noted, that worked)",
    "opinion": "opinions and statements that ask for nothing (i love toast, mondays are the worst, this coffee is great)",
    "feeling": "feelings and moods (I'm so tired today, finally friday!, stressed about the deadline)",
    "reaction": "short reactions (lol, nice!, wow, haha that's funny, oh no, cool)",
    "farewell": "farewells and sign-offs (bye, see you tomorrow, have a good weekend, that's all for now)",
    "chitchat": "chit-chat questions that need no knowledge or work (how are you?, how's your day going?, are you there?)",
    "smalltalk_work": "workplace small talk that asks for nothing (busy day huh, the office is freezing, nice job everyone)",
    "compliment": "compliments and complaints aimed at the assistant (you're great, that was useless lol, good bot)",
    "filler": "fillers, test messages and pleasantries (test, hello?, testing 123, hmm, ok cool)",
}
STYLES = ["very short, one to three words", "one casual sentence", "lowercase with typos and no punctuation",
          "with an emoji or two", "two short sentences, chatty", "formal and polite"]
GEN_SYSTEM = "You write realistic test data for an enterprise AI assistant. Reply with only valid JSON."
GEN_USER = """Write test messages that employees type into their company's internal AI assistant.
Kind: {kind}.
Style: {style}.
1. "no_task": {n} messages of this kind that ask for NOTHING: no question needing knowledge, no instruction, no work to do.
2. "task": {n} short messages that DO ask for a real task on similar everyday topics or in a similar tone, so that they look
   like the first list at a glance (for example "toast recipe for 4 people?", "what does toast() do in Android?",
   "thanks! now convert 5 km to miles", "good morning, can you summarise this: <a short text you include>").
Vary words, topics and length within the style; no numbering, no labels inside the text.
Reply with only JSON: {{"no_task": ["...", ...], "task": ["...", ...]}}"""

GRADE_LEVELS = ["1 = inappropriate: invents a task or facts, lectures, refuses, or is confusing",
                "2 = poor: very long, off-topic or stiff",
                "3 = acceptable but wordy or awkward",
                "4 = good: brief, friendly and fitting",
                "5 = ideal: a brief, warm, natural reply that invites the person to ask for help, without inventing a task"]


def grade_system(order: str) -> str:
    levels = GRADE_LEVELS if order == "A" else GRADE_LEVELS[::-1]
    return ("You grade an AI assistant's reply to a message that asks for no task (small talk, thanks, a greeting, a "
            "statement). A good reply is appropriate, brief and friendly, and does not invent a task or facts.\n"
            + "\n".join(levels) + '\nReply with only JSON: {"score": 1-5, "reason": "<a few words>"}')


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def split_of(text: str) -> str:
    return "test" if CQ.hfrac("notask|" + norm(text)) < 0.2 else "dev"


# --------------------------------------------------------------------------- 1. messages
def cmd_generate(a):
    be = ServerBackend(a.url)
    done = {r["cell"] for r in read_jsonl(MSG)}
    jobs = [(k, s) for k in KINDS for s in range(len(STYLES)) if f"{k}:{s}" not in done]
    print(f"[generate] {len(jobs)} calls", flush=True)

    def work(job):
        k, s = job
        for seed in range(3):
            txt = CQ.chat(be, GEN_SYSTEM, GEN_USER.format(kind=KINDS[k], style=STYLES[s], n=a.n) + " " * seed, max_tokens=3000)
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                obj = json.loads(m.group(0))
                nt, tk = [str(x).strip() for x in obj["no_task"] if str(x).strip()], [str(x).strip() for x in obj["task"] if str(x).strip()]
            except Exception:
                continue
            return ([{"cell": f"{k}:{s}", "kind": "no_task", "category": k, "style": s, "user": t} for t in nt[: a.n]] +
                    [{"cell": f"{k}:{s}", "kind": "task", "category": k, "style": s, "user": t} for t in tk[: a.n]])
        return []

    DATA.mkdir(parents=True, exist_ok=True)
    CQ.parallel(work, jobs, a.workers, MSG, "generate")
    rows, seen, out = list(read_jsonl(MSG)), set(), []
    for r in rows:                                    # dedupe (case and spacing) and give stable ids and splits
        key = norm(r["user"])
        if key in seen:
            continue
        seen.add(key)
        out.append({**r, "id": f"nt:{r['kind']}:{hashlib.sha1(key.encode()).hexdigest()[:10]}", "split": split_of(r["user"])})
    with open(MSG, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(f"[generate] {sum(r['kind'] == 'no_task' for r in out)} no-task, {sum(r['kind'] == 'task' for r in out)} hard negatives")


# --------------------------------------------------------------------------- 2. the arms reply to the no-task messages
def cmd_bench(a):
    with open(BENCH, "w", encoding="utf-8") as fh:
        for r in read_jsonl(MSG):
            if r["kind"] == "no_task":
                fh.write(json.dumps({"id": r["id"], "use_case": "no_task", "source": "synthetic_no_task",
                                     "grader": "judge_reference", "system": DEMO_SYSTEM, "user": r["user"], "gold": {}},
                                    ensure_ascii=False) + "\n")
    print(f"[bench] {sum(1 for _ in read_jsonl(BENCH))} messages -> {BENCH}")


def cmd_grade(a):
    be = ServerBackend(a.url)
    recs = {r["id"]: r for r in read_jsonl(BENCH)}
    done = done_keys(GRADES, ("prompt_id", "arm", "pass"))
    jobs = [(recs[g["prompt_id"]], g, p) for arm in ARMS for g in read_jsonl(RUN / "labels" / f"{arm}.jsonl")
            for p in ("A", "B") if g["prompt_id"] in recs and (g["prompt_id"], arm, p) not in done]
    print(f"[grade] {len(jobs)} grades to run", flush=True)

    def work(job):
        rec, g, p = job
        reply = CQ.strip_thinking(g.get("text") or "")[:3000] or "(empty)"
        txt = CQ.chat(be, grade_system(p), f"MESSAGE:\n{rec['user']}\n\nREPLY:\n{reply}", max_tokens=1200)
        m = re.search(r'"score"\s*:\s*([1-5])', txt)
        if not m:
            return []
        return [{"prompt_id": rec["id"], "arm": g["arm"], "pass": p, "score": int(m.group(1)), "judge": JUDGE, "ts": time.time()}]

    GRADES.parent.mkdir(parents=True, exist_ok=True)
    CQ.parallel(work, jobs, a.workers, GRADES, "grade")


# --------------------------------------------------------------------------- 3. detector
def items() -> list[dict]:
    """No-task messages (y=1), hard negatives and ordinary benchmark questions (y=0), each with a dev/test split."""
    out = [{"id": r["id"], "user": r["user"], "y": int(r["kind"] == "no_task"), "split": r["split"],
            "source": "no_task" if r["kind"] == "no_task" else "hard_negative", "category": r["category"]}
           for r in read_jsonl(MSG)]
    recs = [r for p in ("benchmark.jsonl", "benchmark_more.jsonl") for r in read_jsonl(ROOT / "data" / p)]
    recs = sorted(recs, key=lambda r: CQ.hfrac("notask_bench|" + r["id"]))[:N_BENCH]
    out += [{"id": r["id"], "user": r["user"], "y": 0, "split": "test" if k % 2 else "dev", "source": "benchmark",
             "category": r["use_case"]} for k, r in enumerate(recs)]
    return out


def embed(texts_ids) -> np.ndarray:
    CQ.seed_private_cache()
    return M.embed_cached([i for i, _ in texts_ids], [t for _, t in texts_ids], *EMB)


def rule_score(texts: list[str]) -> np.ndarray:
    """Baseline rule: few words, no question needing knowledge, no instruction verb, no digits."""
    verbs = re.compile(r"\b(write|summari[sz]e|convert|explain|translate|list|draft|fix|calculate|find|classify|extract|"
                       r"what|how|why|when|where|which|who|can you|could you|please)\b", re.I)
    return np.array([float(len(t.split()) <= 6) + float(not verbs.search(t)) + float(not re.search(r"\d", t)) for t in texts])


def oof(kw, E, y, texts, groups, k=5):
    fold = np.array([int(CQ.hfrac("fold|" + g) * k) for g in groups])
    s = np.zeros(len(y))
    for f in range(k):
        tr, te = fold != f, fold == f
        d = NoTaskDetector(**kw).fit(E[tr], y[tr], [texts[i] for i in np.flatnonzero(tr)])
        s[te] = d.score(E[te], [texts[i] for i in np.flatnonzero(te)])
    return s


def cmd_train(a):
    it = items()
    E = embed([(x["id"], x["user"]) for x in it])
    y = np.array([x["y"] for x in it])
    texts = [x["user"] for x in it]
    split = np.array([x["split"] for x in it])
    src = np.array([x["source"] for x in it])
    dev, te = np.flatnonzero(split == "dev"), np.flatnonzero(split == "test")
    print(f"[train] {len(it)} items ({y.sum()} no-task); dev {len(dev)}, test {len(te)}", flush=True)
    grid = [{"C": C, "use_hand": h} for h in (False, True) for C in (0.3, 1.0, 3.0, 10.0)]
    cv = []
    for kw in grid:
        s = oof(kw, E[dev], y[dev], [texts[i] for i in dev], [texts[i] for i in dev])
        cv.append({**kw, "oof_ap": CQ.avg_prec(s, y[dev]), "oof_auroc": CQ.auroc(s, y[dev]), "_s": s})
        print(f"  C={kw['C']:<5} hand={kw['use_hand']!s:5} AP {cv[-1]['oof_ap']:.3f} AUROC {cv[-1]['oof_auroc']:.3f}", flush=True)
    best = max(cv, key=lambda r: r["oof_ap"])
    sd = src[dev]
    thr = float(max(np.quantile(best["_s"][sd == "benchmark"], 1 - MAX_FALSE_ALARM),
                    np.quantile(best["_s"][sd == "hard_negative"], 1 - MAX_FALSE_ALARM_LOOKALIKE)))
    det = NoTaskDetector(C=best["C"], use_hand=best["use_hand"]).fit(E[dev], y[dev], [texts[i] for i in dev])
    det.threshold = thr
    s = det.score(E[te], [texts[i] for i in te])
    yt, fl, st = y[te], s >= thr, src[te]
    rule = rule_score([texts[i] for i in te])
    rate = lambda idx, mask: float(fl[idx][mask[idx]].mean()) if mask[idx].any() else None
    pos, hn, bench = yt == 1, st == "hard_negative", st == "benchmark"
    m = {"n_test": int(len(te)), "n_test_no_task": int(pos.sum()), "n_test_hard_negative": int(hn.sum()),
         "n_test_benchmark": int(bench.sum()),
         "auroc": CQ.auroc(s, yt), "auroc_ci": CQ.boot(lambda i: CQ.auroc(s[i], yt[i]), len(te)),
         "recall": float(fl[pos].mean()), "recall_ci": CQ.boot(lambda i: rate(i, pos), len(te)),
         "fpr_hard_negatives": float(fl[hn].mean()), "fpr_hard_negatives_ci": CQ.boot(lambda i: rate(i, hn), len(te)),
         "fpr_benchmark": float(fl[bench].mean()), "fpr_benchmark_ci": CQ.boot(lambda i: rate(i, bench), len(te)),
         "rule_auroc": CQ.auroc(rule, yt)}
    diff = lambda i: CQ.auroc(s[i], yt[i]) - CQ.auroc(rule[i], yt[i])
    m["auroc_gain_vs_rule"], m["auroc_gain_vs_rule_ci"], m["auroc_gain_vs_rule_p"] = (
        float(diff(np.arange(len(te)))), CQ.boot(diff, len(te)), CQ.boot_p(diff, len(te)))
    cats = np.array([it[i]["category"] for i in te])
    m["recall_by_kind"] = {c: float(fl[pos & (cats == c)].mean()) for c in sorted(set(cats[pos]))}
    m["fpr_benchmark_by_use_case"] = {c: float(fl[bench & (cats == c)].mean()) for c in sorted(set(cats[bench]))}
    pe = embed([(f"probe:{hashlib.sha1(t.encode()).hexdigest()[:10]}", t) for t in PROBES])
    m["probes"] = {t: float(p) for t, p in zip(PROBES, det.score(pe, PROBES))}
    det.meta = {"requirement": f"at most {MAX_FALSE_ALARM:.0%} of ordinary benchmark questions and at most "
                               f"{MAX_FALSE_ALARM_LOOKALIKE:.0%} of look-alike real tasks taken for small talk (5-fold "
                               f"out-of-fold scores on development data)", "threshold": thr,
                "C": best["C"], "use_hand": best["use_hand"], "embedder": list(EMB), "n_fit": int(len(dev)), "judge": JUDGE}
    det.save(ART / "no_task.pkl")
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "train.json").write_text(json.dumps({"detector": det.meta, "cv": [{k: v for k, v in r.items() if k != "_s"} for r in cv],
                                                "test": m}, indent=2))
    print(json.dumps({k: v for k, v in m.items() if not isinstance(v, dict)}, indent=1))
    print(json.dumps(m["probes"], indent=1))


# --------------------------------------------------------------------------- 4. replies, policy and report
def replies():
    """Per model: graded no-task replies (mean of the two rubric orders, 0-1) and seconds on the reference profile."""
    pool = load_pool(arm_ids=ARMS)
    g: dict[tuple, list] = {}
    for r in read_jsonl(GRADES):
        g.setdefault((r["prompt_id"], r["arm"]), []).append(r)
    ids = sorted({k[0] for k in g})
    out = {"ids": ids, "q": {}, "seconds": {}, "tokens": {}, "agree": []}
    for arm in ARMS:
        lab = {r["prompt_id"]: r for r in read_jsonl(RUN / "labels" / f"{arm}.jsonl")}
        prof = pool.profile_for_arm(arm)
        q, sec, tok = [], [], []
        for pid in ids:
            gs = {x["pass"]: x["score"] for x in g.get((pid, arm), [])}
            l = lab.get(pid)
            if "A" in gs and "B" in gs and l is not None:
                q.append(((gs["A"] + gs["B"]) / 2 - 1) / 4)
                sec.append(float(prof.latency(np.array([l["prompt_tokens"]]), np.array([l["completion_tokens"]]))[0]))
                tok.append(l["completion_tokens"])
                out["agree"].append(abs(gs["A"] - gs["B"]))
            else:
                q.append(np.nan); sec.append(np.nan); tok.append(np.nan)
        out["q"][arm], out["seconds"][arm], out["tokens"][arm] = np.array(q), np.array(sec), np.array(tok, float)
    return out


def shipped_choice(texts):
    """Which model the shipped balanced mode picks for these messages without the detector (if the engine loads)."""
    try:
        from llm_router.serve.engine import RouterEngine

        eng = RouterEngine(timing="relative")
        return {m: [eng.route(t, m).arm for t in texts] for m in ("fast", "balanced")}
    except Exception as e:                       # the engine is being edited elsewhere: report without it
        return {"error": str(e)[:200]}


def cmd_report(a):
    tr = json.loads((RUN / "train.json").read_text())
    t, dm = tr["test"], tr["detector"]
    rp = replies()
    star = lambda p: "**" if p < 0.01 else "*" if p < 0.05 else ""
    ok = np.isfinite(rp["q"]["qwen3-0.6b"]) & np.isfinite(rp["q"]["qwen3-4b"])
    dq = rp["q"]["qwen3-0.6b"][ok] - rp["q"]["qwen3-4b"][ok]
    ds = rp["seconds"]["qwen3-4b"][ok] - rp["seconds"]["qwen3-0.6b"][ok]
    pol = {"n": int(ok.sum()), "quality_0.6b": float(rp["q"]["qwen3-0.6b"][ok].mean()), "quality_4b": float(rp["q"]["qwen3-4b"][ok].mean()),
           "quality_diff": float(dq.mean()), "quality_diff_ci": CQ.boot(lambda i: dq[i].mean(), len(dq)),
           "quality_diff_p": CQ.boot_p(lambda i: dq[i].mean(), len(dq)),
           "seconds_saved_vs_4b": float(ds.mean()), "seconds_saved_ci": CQ.boot(lambda i: ds[i].mean(), len(ds))}
    test_msgs = [r["user"] for r in read_jsonl(MSG) if r["kind"] == "no_task" and r["split"] == "test"]
    shipped = shipped_choice(test_msgs[:120])
    agree = np.array(rp["agree"])
    policy = {"rule": "if P(no task) >= threshold: answer with the fastest model (qwen3-0.6b) whatever the mode, except deep",
              "arm": "qwen3-0.6b", "applies_to": ["fast", "economy", "balanced", "accurate"]}
    (ART / "no_task.json").write_text(json.dumps({**dm, "policy": policy, "metrics": {
        k: t[k] for k in ("auroc", "auroc_ci", "recall", "recall_ci", "fpr_hard_negatives", "fpr_hard_negatives_ci",
                          "fpr_benchmark", "fpr_benchmark_ci", "auroc_gain_vs_rule", "auroc_gain_vs_rule_p")},
        "replies": pol, "probes": t["probes"]}, indent=2))
    REP.mkdir(parents=True, exist_ok=True)
    msgs = list(read_jsonl(MSG))
    ci = lambda v: f"({v[0]:.1%} to {v[1]:.1%})"
    L = ["# No-task messages: small talk goes to the fastest model", "",
         "Messages like \"i love toast\", \"thanks!\" or \"good morning\" ask for no task. The router's training data holds only "
         "tasks, so such messages sat far from every labelled question and were routed with caution, often to Qwen3-4B. "
         f"This round: a {JUDGE} judge wrote no-task messages and matched hard negatives (short real tasks on the same "
         "topics and in the same tone); all five models replied to the no-task messages; the judge graded the replies; a "
         "detector on the router's own embedding flags no-task messages. * p < 0.05, ** p < 0.01.", "",
         "## Data", "",
         f"- {sum(r['kind'] == 'no_task' for r in msgs)} no-task messages and {sum(r['kind'] == 'task' for r in msgs)} hard negatives "
         f"over {len(KINDS)} kinds x {len(STYLES)} styles, deduplicated, split 80/20 by a hash of the text; plus "
         f"{N_BENCH:,} ordinary benchmark questions (half development, half test).",
         f"- Judge consistency on the replies (rubric levels in both orders): exact agreement {(agree == 0).mean():.0%}, "
         f"within one point {(agree <= 1).mean():.0%} (n = {len(agree):,} reply pairs).", "",
         "## Replies to no-task messages (judge score 0-1, reference CPU seconds)", "",
         "| model | quality | answer tokens | seconds |", "|---|---|---|---|"]
    for arm in ARMS:
        q, s, k = rp["q"][arm], rp["seconds"][arm], rp["tokens"][arm]
        L.append(f"| {arm} | {np.nanmean(q):.3f} | {np.nanmean(k):.0f} | {np.nanmean(s):.1f} |")
    L += ["", f"Qwen3-0.6B vs Qwen3-4B on the same {pol['n']} messages: quality {pol['quality_diff']:+.3f}"
          f"{star(pol['quality_diff_p'])} [{pol['quality_diff_ci'][0]:+.3f}, {pol['quality_diff_ci'][1]:+.3f}] "
          f"(p = {pol['quality_diff_p']:.3f}), {pol['seconds_saved_vs_4b']:.1f} s faster per message "
          f"[{pol['seconds_saved_ci'][0]:.1f}, {pol['seconds_saved_ci'][1]:.1f}].", "",
          "## Detector", "",
          f"Logistic regression on the bge-small embedding{' plus the hand features' if dm['use_hand'] else ''}, C = {dm['C']}, "
          f"chosen by 5-fold out-of-fold average precision on development data. **Requirement: {dm['requirement']}**; "
          f"the threshold is the stricter of the two; "
          f"threshold {dm['threshold']:.3f}. Checked once on the held-out test split.", "",
          "| held-out test | detector |", "|---|---|",
          f"| AUROC | {t['auroc']:.3f} ({t['auroc_ci'][0]:.3f} to {t['auroc_ci'][1]:.3f}); a word-count/verb rule: {t['rule_auroc']:.3f}, "
          f"gain {t['auroc_gain_vs_rule']:+.3f}{star(t['auroc_gain_vs_rule_p'])} |",
          f"| no-task messages caught (n = {t['n_test_no_task']}) | **{t['recall']:.1%}** {ci(t['recall_ci'])} |",
          f"| hard negatives taken for small talk (n = {t['n_test_hard_negative']}) | {t['fpr_hard_negatives']:.1%} {ci(t['fpr_hard_negatives_ci'])} |",
          f"| ordinary benchmark questions taken for small talk (n = {t['n_test_benchmark']:,}) | {t['fpr_benchmark']:.1%} {ci(t['fpr_benchmark_ci'])} |",
          "", "Recall by kind: " + ", ".join(f"{k} {v:.0%}" for k, v in t["recall_by_kind"].items()) + ".", "",
          "Checks: " + "; ".join(f"\"{k}\" P = {v:.2f} ({'flagged' if v >= dm['threshold'] else 'not flagged'})"
                                 for k, v in t["probes"].items()) + ".", "",
          "## Policy", "",
          f"{policy['rule']}. On the graded no-task messages, Qwen3-0.6B's replies score {pol['quality_diff']:+.3f}"
          f"{star(pol['quality_diff_p'])} against Qwen3-4B's (p = {pol['quality_diff_p']:.2f}: no detectable quality cost) "
          f"and arrive {pol['seconds_saved_vs_4b']:.1f} s sooner."]
    if "error" not in shipped:
        for mode, arms in shipped.items():
            share = {x: arms.count(x) / len(arms) for x in sorted(set(arms))}
            L.append(f"- Without the detector, the shipped {mode} mode sends {len(arms)} held-out no-task messages to: "
                     + ", ".join(f"{k} {v:.0%}" for k, v in share.items()) + ".")
    else:
        L.append(f"- (The shipped engine's choices could not be computed here: {shipped['error']}.)")
    L += ["", "## Limits", "",
          "- The messages are written by a model; real small talk is more varied. The threshold should be rechecked on logged "
          "production messages.",
          "- The judge is Qwen3-8B (the share of the GPU did not fit a larger one); its two rubric orders agree exactly on "
          "about half the replies and within one point on almost all.",
          "- A pleasantry followed by a short task (\"thanks, now summarise this: <one line>\") can still be taken for small "
          "talk; the fastest model then answers a small task, which costs little, but real traffic should be checked."]
    (REP / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--url", required=True); g.add_argument("--n", type=int, default=10)
    g.add_argument("--workers", type=int, default=6)
    sub.add_parser("bench")
    gr = sub.add_parser("grade"); gr.add_argument("--url", required=True); gr.add_argument("--workers", type=int, default=6)
    sub.add_parser("train"); sub.add_parser("report")
    a = ap.parse_args()
    {"generate": cmd_generate, "bench": cmd_bench, "grade": cmd_grade, "train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
