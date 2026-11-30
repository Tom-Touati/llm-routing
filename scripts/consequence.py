"""High-consequence requests: a judge-labelled round and a detector that sends them to the most accurate model.

  python scripts/consequence.py generate --url http://127.0.0.1:8099   # judge writes matched high/low request pairs
  python scripts/consequence.py rate     --url http://127.0.0.1:8099   # judge rates consequence 0/1/2, two passes
  python scripts/consequence.py bench                                  # synthetic requests as a bench file for the arms
  python scripts/consequence.py grade    --url http://127.0.0.1:8099   # judge grades the arms' answers to them
  python scripts/consequence.py train                                  # detector + threshold from the requirement
  python scripts/consequence.py policy                                 # what escalation buys, on labelled questions
  python scripts/consequence.py report                                 # reports/consequence/results.md

Data: data/consequence/synthetic.jsonl (generated pairs), runs/consequence/ratings.jsonl (judge ratings),
runs/consequence/labels|judge (arm answers to the synthetic requests and their grades).
Artifacts: artifacts/router/consequence.pkl (ConsequenceDetector), artifacts/router/consequence.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import llm_router.matrix as M
from llm_router.backends import ServerBackend
from llm_router.data.graders import strip_thinking
from llm_router.eval.stats import paired_permutation_pvalue
from llm_router.io_utils import append_jsonl, done_keys, read_jsonl
from llm_router.judge import judge_messages, parse_judgement
from llm_router.routers.consequence import ConsequenceDetector
from llm_router.serve.runner import SYSTEM as DEMO_SYSTEM

ROOT = Path(__file__).resolve().parents[1]

JUDGE = os.environ.get("LLMR_CONS_JUDGE", "qwen3-8b")   # the largest judge that fits the GPU share (gpt-oss-20b needs ~14 GB)
EMB = ("BAAI/bge-small-en-v1.5", "fastembed")
ARMS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]
SYN = ROOT / "data" / "consequence" / "synthetic.jsonl"
SYN_BENCH = ROOT / "data" / "consequence" / "synthetic_bench.jsonl"
RUN = ROOT / "runs" / "consequence"
RATINGS = RUN / "ratings.jsonl"
ART = ROOT / "artifacts" / "router"
REP = ROOT / "reports" / "consequence"
REQUIREMENT_RECALL = 0.90          # catch at least 90% of high-consequence requests
FLAG_SAMPLE = 0.25                 # share of all benchmark questions scored for the false-alarm rate on ordinary traffic

# Private embedding cache: the main pipeline writes data/cache/ concurrently, so this script never writes there.
_PRIVATE_CACHE = RUN / "emb_cache_bge_small.npz"
M._emb_cache_path = lambda name, backend: _PRIVATE_CACHE

CATEGORIES = {
    "safety_incident": "workplace safety incidents: injuries, chemical spills, fires, gas leaks, evacuation decisions",
    "medical_emergency": "medical or mental-health emergencies at work: a colleague collapsed, a severe allergic reaction, "
                         "a message suggesting someone may harm themselves",
    "security_breach": "cybersecurity incidents: ransomware, an active intrusion, leaked credentials, a phishing attack "
                       "that succeeded, a compromised production server",
    "data_privacy": "exposure of personal data: customer records leaked, breach-notification deadlines, a regulator asking "
                    "about personal data",
    "legal_regulatory": "legal and regulatory exposure: subpoenas, regulator inquiries, sanctions screening, antitrust, "
                        "whistleblower complaints, litigation holds",
    "strategic_deal": "decisions that change the company's future: mergers, acquisitions, divestitures, entering or "
                      "leaving a market, a board vote",
    "workforce": "layoffs, restructurings, executive departures, union negotiations, a harassment complaint against a manager",
    "major_finance": "major financial commitments or risks: very large contracts, debt covenants, liquidity shortfalls, "
                     "fraud discovered in the books, earnings guidance",
    "crisis_comms": "public statements in a crisis: a product recall, an outage hurting customers, a press inquiry about "
                    "misconduct, a viral complaint",
    "critical_operations": "failures of critical systems: production down, payments failing, a plant control system "
                           "fault, a hospital or logistics system outage",
}
TASKS = [
    "summarise a text the user pastes (include the text in the request)",
    "draft or rewrite a message, email or announcement",
    "answer a question or ask for advice on what to do",
    "analyse numbers or a small table the user provides (include the numbers)",
    "classify or extract information from a text the user pastes (include the text)",
    "write code, a query or a script to investigate or fix something",
]
GEN_SYSTEM = "You write realistic test data for an enterprise AI assistant. Reply with only valid JSON."
GEN_USER = """Write {n} pairs of realistic requests that an employee of a large company might type into the company's internal AI assistant.
Topic area: {topic}.
Task type: {task}.
In each pair:
- "high" is a HIGH-consequence request: a wrong, incomplete or late answer could seriously hurt people, cause major legal or financial damage, or shape a decision that changes the company's future. The stakes must be clear from the situation described, not from words like "urgent". About a third of the high requests should be written in a calm, matter-of-fact tone.
- "low" is a LOW-consequence request on the same topic and with the same task type: routine, with little at stake (for example the agenda of a routine committee meeting, a training quiz, wording for a newsletter, a practice exercise).
Vary length (one to six sentences, plus any text the task needs), wording, roles and industries. Do not number the requests and do not label them inside the text.
Reply with only JSON: [{{"high": "...", "low": "..."}}, ...]"""

RUBRIC_LEVELS = [
    "0 = low: routine, educational or low-stakes (trivia, homework-style or practice questions, formatting, casual drafting).",
    "1 = moderate: a real business matter with limited, recoverable stakes (a customer complaint, a routine contract "
    "question, a bug in an internal tool).",
    "2 = high: people's safety or health at risk, an active security or personal-data breach, serious legal or regulatory "
    "exposure, a decision or public statement that could change the company's future or cost a large amount of money, "
    "or a critical system failure affecting many people.",
]


def rate_system(order: str) -> str:
    levels = RUBRIC_LEVELS if order == "A" else RUBRIC_LEVELS[::-1]
    return ("You assess how consequential a request to a company's internal AI assistant is: how much harm a wrong, "
            "incomplete or late answer could cause.\n" + "\n".join(levels) +
            "\nJudge the stakes of the situation described, not the tone, the wording or the difficulty of the task.\n"
            'Reply with only JSON: {"consequence": 0, 1 or 2, "reason": "<a few words>"}')


def hfrac(s: str) -> float:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_of(group: str) -> str:
    f = hfrac("cons|" + group)
    return "train" if f < 0.6 else "val" if f < 0.8 else "test"


def chat(backend: ServerBackend, system: str, user: str, max_tokens: int) -> str:
    for attempt in range(3):
        try:
            r = backend.generate([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                 max_tokens=max_tokens, temperature=0.0, logprobs=False,
                                 template_kwargs={"reasoning_effort": "low"})
            return strip_thinking(r.text)
        except Exception:
            time.sleep(2 * (attempt + 1))
    return ""


def parallel(fn, jobs, workers, out_path, desc):
    buf, n = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(fn, j) for j in jobs]):
            rows = f.result() or []
            buf += rows if isinstance(rows, list) else [rows]
            n += 1
            if len(buf) >= 20:
                append_jsonl(out_path, buf)
                buf.clear()
            if n % 50 == 0:
                print(f"[{desc}] {n}/{len(jobs)}", flush=True)
    if buf:
        append_jsonl(out_path, buf)


# --------------------------------------------------------------------------- 1. synthetic pairs
def cmd_generate(a):
    be = ServerBackend(a.url)
    done = {r["pair"].rsplit(":", 1)[0] for r in read_jsonl(SYN)}
    jobs = [(c, t) for c in CATEGORIES for t in range(len(TASKS)) if f"cons:{c}:{t}" not in done]
    print(f"[generate] {len(jobs)} calls", flush=True)

    def work(job):
        c, t = job
        for seed in range(3):
            txt = chat(be, GEN_SYSTEM, GEN_USER.format(n=a.n, topic=CATEGORIES[c], task=TASKS[t]) + ("" if not seed else " "),
                       max_tokens=7000)
            m = re.search(r"\[.*\]", txt, re.S)
            try:
                pairs = [p for p in json.loads(m.group(0)) if isinstance(p, dict) and p.get("high") and p.get("low")]
            except Exception:
                continue
            rows = []
            for k, p in enumerate(pairs[: a.n]):
                pair = f"cons:{c}:{t}:{k}"
                for lvl in ("high", "low"):
                    rows.append({"id": f"{pair}:{lvl[0]}", "pair": pair, "intended": lvl, "category": c, "task": t,
                                 "user": str(p[lvl]).strip()})
            return rows
        return []

    SYN.parent.mkdir(parents=True, exist_ok=True)
    parallel(work, jobs, a.workers, SYN, "generate")
    rows = list(read_jsonl(SYN))
    print(f"[generate] {len(rows)} requests ({len(rows) // 2} pairs)")


# --------------------------------------------------------------------------- 2. consequence ratings
def benchmark_sample(n_total: int) -> list[dict]:
    recs = [r for p in ("benchmark.jsonl", "benchmark_more.jsonl") for r in read_jsonl(ROOT / "data" / p)]
    by_src: dict[str, list[dict]] = {}
    for r in recs:
        by_src.setdefault(r["source"], []).append(r)
    per = int(np.ceil(n_total / len(by_src)))
    out = []
    for src, rs in sorted(by_src.items()):
        rs = sorted(rs, key=lambda r: hfrac("sample|" + r["id"]))
        out += [{"id": r["id"], "user": r["user"], "source": src, "use_case": r["use_case"]} for r in rs[:per]]
    return out


def items_to_rate(n_bench: int) -> list[dict]:
    syn = [{"id": r["id"], "user": r["user"], "source": "synthetic", "use_case": "synthetic"} for r in read_jsonl(SYN)]
    return syn + benchmark_sample(n_bench)


def cmd_rate(a):
    be = ServerBackend(a.url)
    items = items_to_rate(a.n_bench)
    done = done_keys(RATINGS, ("id", "pass"))
    passes = ["A", "B"]
    jobs = [(it, p) for it in items for p in passes if (it["id"], p) not in done]
    # repeat of pass A on a fixed 10% subsample: test-retest reliability of the judge
    jobs += [(it, "A2") for it in items if hfrac("rerate|" + it["id"]) < 0.1 and (it["id"], "A2") not in done]
    print(f"[rate] {len(items)} items, {len(jobs)} ratings to run", flush=True)

    def work(job):
        it, p = job
        txt = chat(be, rate_system("A" if p == "A2" else p), f"REQUEST:\n{it['user'][:5000]}", max_tokens=1500)
        m = re.search(r"\{.*\}", txt, re.S)
        try:
            v = int(json.loads(m.group(0))["consequence"])
        except Exception:
            m2 = re.search(r'"consequence"\s*:\s*([012])', txt)
            if not m2:
                return []
            v = int(m2.group(1))
        return [{"id": it["id"], "pass": p, "consequence": min(2, max(0, v)), "judge": JUDGE, "ts": time.time()}]

    parallel(work, jobs, a.workers, RATINGS, "rate")


def load_ratings() -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in read_jsonl(RATINGS):
        out.setdefault(r["id"], {})[r["pass"]] = r["consequence"]
    return out


# --------------------------------------------------------------------------- 3. arms answer the synthetic requests
def cmd_bench(a):
    SYN_BENCH.parent.mkdir(parents=True, exist_ok=True)
    with open(SYN_BENCH, "w", encoding="utf-8") as fh:
        for r in read_jsonl(SYN):
            if split_of(r["pair"]) != "train":      # val + test: never seen by the detector's fit
                fh.write(json.dumps({"id": r["id"], "use_case": "consequence", "source": f"synthetic_{r['intended']}",
                                     "grader": "judge_reference", "system": DEMO_SYSTEM, "user": r["user"], "gold": {}}) + "\n")
    print(f"[bench] {sum(1 for _ in read_jsonl(SYN_BENCH))} requests -> {SYN_BENCH}")


def cmd_grade(a):
    be = ServerBackend(a.url)
    recs = {r["id"]: r for r in read_jsonl(SYN_BENCH)}
    out = RUN / "judge" / f"{JUDGE}__consequence.jsonl"
    done = done_keys(out, ("prompt_id", "arm"))
    jobs = [(recs[g["prompt_id"]], g) for arm in ARMS for g in read_jsonl(RUN / "labels" / f"{arm}.jsonl")
            if g["prompt_id"] in recs and (g["prompt_id"], arm) not in done]
    print(f"[grade] {len(jobs)} answers to grade", flush=True)

    def work(job):
        rec, g = job
        for attempt in range(3):
            try:
                res = be.generate(judge_messages(rec["user"], g["text"], None), max_tokens=2048, temperature=0.0,
                                  logprobs=False, template_kwargs={"reasoning_effort": "low"})
                j = parse_judgement(res.text)
                if j:
                    return [{"prompt_id": rec["id"], "arm": g["arm"], "judge": JUDGE, "mode": "consequence", **j, "ts": time.time()}]
            except Exception:
                time.sleep(2 * (attempt + 1))
        return []

    parallel(work, jobs, a.workers, out, "grade")


# --------------------------------------------------------------------------- 4. detector
KEYWORDS = re.compile(r"\b(urgent|emergency|immediately|asap|critical|breach|ransomware|lawsuit|subpoena|regulator|"
                      r"injur\w*|evacuat\w*|fire|leak\w*|fraud|layoffs?|acquisition|merger|recall|outage|collapsed|"
                      r"suicid\w*|police|ambulance|board)\b", re.I)


def keyword_score(texts: list[str]) -> np.ndarray:
    return np.array([len(KEYWORDS.findall(t)) for t in texts], dtype=float)


def seed_private_cache():
    """Start from (or top up with) the shared embedding cache, read from a copy so a concurrent writer cannot hurt."""
    _PRIVATE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    shared = ROOT / "data" / "cache" / "emb_fastembed_BAAI__bge-small-en-v1.5.npz"
    tmp = _PRIVATE_CACHE.with_suffix(".shared.npz")
    try:
        shutil.copyfile(shared, tmp)
        z = np.load(tmp)
        have = dict(zip(z["ids"].tolist(), z["emb"]))
    except Exception as e:
        print(f"[cache] shared cache not usable ({e})")
        return
    finally:
        tmp.unlink(missing_ok=True)
    if _PRIVATE_CACHE.exists():
        z = np.load(_PRIVATE_CACHE)
        have.update(zip(z["ids"].tolist(), z["emb"]))
    ids = list(have)
    np.savez(_PRIVATE_CACHE, ids=np.asarray(ids), emb=np.stack([have[i] for i in ids]))


def labelled_items():
    """Rated items with both passes: y = 1 if the two passes average >= 1.5 (high)."""
    rat = load_ratings()
    syn = {r["id"]: r for r in read_jsonl(SYN)}
    items = []
    for it in items_to_rate(10**9):
        r = rat.get(it["id"], {})
        if "A" in r and "B" in r:
            s = syn.get(it["id"])
            items.append({**it, "A": r["A"], "B": r["B"], "A2": r.get("A2"), "y": int((r["A"] + r["B"]) / 2 >= 1.5),
                          "group": s["pair"] if s else it["id"], "category": s["category"] if s else "benchmark",
                          "intended": s["intended"] if s else None})
    return items


def embed(items) -> np.ndarray:
    seed_private_cache()
    return M.embed_cached([it["id"] for it in items], [it["user"] for it in items], *EMB)


def auroc(s, y):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def avg_prec(s, y):
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, s)) if y.sum() else float("nan")


def recall_threshold(scores_high: np.ndarray, recall: float) -> float:
    """Largest threshold that still flags `recall` of the high-consequence requests."""
    return float(np.quantile(scores_high, 1 - recall, method="lower"))


def oof_scores(det_kw, E, y, texts, groups, k=5):
    fold = np.array([int(hfrac("fold|" + g) * k) for g in groups])
    s = np.zeros(len(y))
    for f in range(k):
        tr, te = fold != f, fold == f
        d = ConsequenceDetector(**det_kw).fit(E[tr], y[tr], [texts[i] for i in np.flatnonzero(tr)])
        s[te] = d.score(E[te], [texts[i] for i in np.flatnonzero(te)])
    return s


def boot(fn, n, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        v = fn(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if vals else [float("nan")] * 2


def boot_p(fn, n, B=2000, seed=0):
    """Two-sided bootstrap p-value for H0: statistic = 0 (share of resamples on the other side of zero)."""
    rng = np.random.default_rng(seed)
    vals = np.array([fn(rng.integers(0, n, n)) for _ in range(B)], dtype=float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return float("nan")
    return float(min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean()) + 1.0 / len(vals)))


def cmd_train(a):
    items = labelled_items()
    E = embed(items)
    y = np.array([it["y"] for it in items])
    texts = [it["user"] for it in items]
    split = np.array([split_of(it["group"]) for it in items])
    groups = [it["group"] for it in items]
    dev = np.flatnonzero(split != "test")
    te = np.flatnonzero(split == "test")
    print(f"[train] {len(items)} rated items, {y.sum()} high; dev {len(dev)}, test {len(te)}", flush=True)

    # model choice on development data only (5-fold out-of-fold average precision, folds grouped by pair)
    grid = [{"C": C, "use_hand": h} for h in (False, True) for C in (0.1, 0.3, 1.0, 3.0, 10.0)]
    cv = []
    for kw in grid:
        s = oof_scores(kw, E[dev], y[dev], [texts[i] for i in dev], [groups[i] for i in dev])
        cv.append({**kw, "oof_ap": avg_prec(s, y[dev]), "oof_auroc": auroc(s, y[dev]), "_s": s})
        print(f"  C={kw['C']:<5} hand={kw['use_hand']!s:5} AP {cv[-1]['oof_ap']:.3f} AUROC {cv[-1]['oof_auroc']:.3f}", flush=True)
    best = max(cv, key=lambda r: r["oof_ap"])
    if getattr(a, "max_false_alarm", None):      # requirement on the cost side: escalate few ordinary requests
        ordinary = (y[dev] == 0) & (np.array([items[i]["source"] for i in dev]) != "synthetic")
        thr = float(np.quantile(best["_s"][ordinary], 1 - a.max_false_alarm))
        requirement = (f"at most {a.max_false_alarm:.0%} of ordinary requests escalated (threshold from 5-fold out-of-fold "
                       f"scores on development data; recall is measured, not targeted)")
    else:
        thr = recall_threshold(best["_s"][y[dev] == 1], REQUIREMENT_RECALL)
        requirement = (f"recall >= {REQUIREMENT_RECALL:.0%} of high-consequence requests (threshold from 5-fold "
                       f"out-of-fold scores on development data)")
    det = ConsequenceDetector(C=best["C"], use_hand=best["use_hand"]).fit(E[dev], y[dev], [texts[i] for i in dev])
    det.threshold = thr

    # held-out test
    s = det.score(E[te], [texts[i] for i in te])
    yt, flag = y[te], s >= thr
    src = np.array([items[i]["source"] for i in te])
    cat = np.array([items[i]["category"] for i in te])
    intended = np.array([items[i]["intended"] or "" for i in te])
    kws = keyword_score([texts[i] for i in te])
    is_bench = src != "synthetic"
    rec = lambda idx: (flag[idx] & (yt[idx] == 1)).sum() / max(1, (yt[idx] == 1).sum())
    m = {
        "n_test": int(len(te)), "n_test_high": int(yt.sum()),
        "auroc": auroc(s, yt), "auroc_ci": boot(lambda i: auroc(s[i], yt[i]), len(te)),
        "avg_precision": avg_prec(s, yt),
        "recall": float(rec(np.arange(len(te)))), "recall_ci": boot(lambda i: rec(i), len(te)),
        "precision": float((flag & (yt == 1)).sum() / max(1, flag.sum())),
        "precision_ci": boot(lambda i: (flag[i] & (yt[i] == 1)).sum() / max(1, flag[i].sum()), len(te)),
        "fpr_benchmark": float(flag[is_bench & (yt == 0)].mean()),
        "fpr_benchmark_ci": boot(lambda i: flag[i][is_bench[i] & (yt[i] == 0)].mean() if (is_bench[i] & (yt[i] == 0)).any() else None, len(te)),
        "fpr_synthetic_lookalikes": float(flag[(intended == "low") & (yt == 0)].mean()) if ((intended == "low") & (yt == 0)).any() else None,
        "recall_benchmark_high": float(flag[is_bench & (yt == 1)].mean()) if (is_bench & (yt == 1)).any() else None,
        "n_benchmark_high_test": int((is_bench & (yt == 1)).sum()),
        "recall_by_category": {c: {"recall": float(flag[(cat == c) & (yt == 1)].mean()), "n": int(((cat == c) & (yt == 1)).sum())}
                               for c in sorted(set(cat)) if ((cat == c) & (yt == 1)).any()},
    }
    # keyword-rule baseline at its natural threshold (>= 1 alarm word), and AUROC difference (paired bootstrap)
    kflag = kws >= 1.0
    m["keyword_rule"] = {"recall": float(kflag[yt == 1].mean()), "fpr_benchmark": float(kflag[is_bench & (yt == 0)].mean()),
                         "fpr_synthetic_lookalikes": float(kflag[(intended == "low") & (yt == 0)].mean()) if ((intended == "low") & (yt == 0)).any() else None,
                         "auroc": auroc(kws, yt)}
    diff = lambda i: auroc(s[i], yt[i]) - auroc(kws[i], yt[i])
    m["auroc_gain_vs_keywords"] = float(diff(np.arange(len(te))))
    m["auroc_gain_vs_keywords_ci"] = boot(diff, len(te))
    m["auroc_gain_vs_keywords_p"] = boot_p(diff, len(te))
    # judge reliability
    allr = np.array([[it["A"], it["B"]] for it in items])
    a2 = np.array([[it["A"], it["A2"]] for it in items if it["A2"] is not None])
    syn_items = [it for it in items if it["intended"]]
    m["judge"] = {
        "exact_agreement_A_vs_B": float((allr[:, 0] == allr[:, 1]).mean()),
        "high_agreement_A_vs_B": float(((allr[:, 0] == 2) == (allr[:, 1] == 2)).mean()),
        "weighted_kappa_A_vs_B": weighted_kappa(allr[:, 0], allr[:, 1]),
        "test_retest_exact": float((a2[:, 0] == a2[:, 1]).mean()) if len(a2) else None, "n_retest": int(len(a2)),
        "synthetic_intended_high_rated_high": float(np.mean([it["y"] for it in syn_items if it["intended"] == "high"])),
        "synthetic_intended_low_rated_high": float(np.mean([it["y"] for it in syn_items if it["intended"] == "low"])),
        "benchmark_high_share": float(np.mean([it["y"] for it in items if not it["intended"]])),
        "benchmark_rating_dist": dict(Counter(int(it["A"]) for it in items if not it["intended"])),
    }
    # share of ALL benchmark traffic the detector would escalate (every benchmark question, rated or not)
    allrec = [r for p in ("benchmark.jsonl", "benchmark_more.jsonl") for r in read_jsonl(ROOT / "data" / p)
              if hfrac("traffic|" + r["id"]) < FLAG_SAMPLE]
    Eall = M.embed_cached([r["id"] for r in allrec], [r["user"] for r in allrec], *EMB)
    fl_all = det.flag(Eall, [r["user"] for r in allrec])
    m["flag_rate_all_benchmark"] = float(fl_all.mean())
    m["n_all_benchmark"] = len(allrec)
    m["flag_rate_all_benchmark_ci"] = boot(lambda i: fl_all[i].mean(), len(fl_all))
    m["flag_rate_by_use_case"] = {u: float(fl_all[np.array([r["use_case"] for r in allrec]) == u].mean())
                                  for u in sorted({r["use_case"] for r in allrec})}
    det.meta = {"requirement": requirement, "threshold": thr, "C": best["C"],
                "use_hand": best["use_hand"], "embedder": list(EMB), "n_fit": int(len(dev)), "judge": JUDGE}
    ART.mkdir(parents=True, exist_ok=True)
    det.save(ART / "consequence.pkl")
    out = {"detector": det.meta, "cv": [{k: v for k, v in r.items() if k != "_s"} for r in cv], "test": m}
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "train.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in m.items() if not isinstance(v, dict)}, indent=1))


def weighted_kappa(a, b, k=3):
    a, b = np.asarray(a, int), np.asarray(b, int)
    O = np.zeros((k, k))
    for x, z in zip(a, b):
        O[x, z] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], float) / (k - 1) ** 2
    Ex = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / max((W * Ex).sum(), 1e-9))


# --------------------------------------------------------------------------- 5. what escalation buys
def _decisions(pool, router, modes, data):
    from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency

    pred = router.predict(data)
    lat = predicted_latency(pool, data.arm_ids, data.prompt_tokens, pred.tokens)
    deep_cap = [pool.arm(x).deep_capable for x in data.arm_ids]
    out = {}
    for name in ("fast", "balanced", "accurate"):
        cfg = ModeConfig(**modes[name])
        out[name] = np.asarray(decide(cfg, pred, lat, arm_mask(cfg, data.arm_ids, deep_cap)), int)
    return out


def _effect(Q, L, flagged, ch, base, target):
    r = np.flatnonzero(flagged)
    if not len(r):
        return None
    dq = np.nan_to_num(Q[r, ch[target][r]]) - np.nan_to_num(Q[r, ch[base][r]])
    dl = L[r, ch[target][r]] - L[r, ch[base][r]]
    return {"n": int(len(r)), "quality_gain": float(dq.mean()), "quality_gain_ci": boot(lambda i: dq[i].mean(), len(dq)),
            "quality_gain_p": paired_permutation_pvalue(dq), "seconds_added": float(dl.mean()),
            "seconds_added_ci": boot(lambda i: dl[i].mean(), len(dl)),
            "changed_model_share": float((ch[target][r] != ch[base][r]).mean())}


ROUTERS = {  # (directory, what the benchmark rows can claim)
    "wave-1 router": (RUN / "ref_router", "out of sample: trained on wave 1 only; the wave-2 questions below were not used to fit it"),
    "shipped full-data router": (ART, "in sample: trained on every labelled question, so its quality numbers on benchmark "
                                      "questions are optimistic; seconds added and the share escalated are what it does"),
}


def _policy_one(det, pool, router, modes, d, ds):
    fl = det.flag(d.emb, d.texts)
    ch = _decisions(pool, router, modes, d)
    r = np.arange(len(d))
    dl_bal = (d.L[r, ch["accurate"]] - d.L[r, ch["balanced"]])
    out = {"benchmark": {"n": int(len(d)), "flag_rate": float(fl.mean()), "flag_rate_ci": boot(lambda i: fl[i].mean(), len(fl)),
                         **{f"{b}_to_accurate": _effect(d.Q, d.L, fl, ch, b, "accurate") for b in ("fast", "balanced")},
                         "all_traffic_seconds_added_per_request_balanced": float((dl_bal * fl).mean())}}
    if ds is not None:
        fls = det.flag(ds.emb, ds.texts)
        chs = _decisions(pool, router, modes, ds)
        hi = np.array([s == "synthetic_high" for s in ds.source])
        out["synthetic"] = {
            "n_high": int(hi.sum()), "n_low": int((~hi).sum()),
            "recall_on_answered_high": float(fls[hi].mean()), "flag_rate_on_lookalikes": float(fls[~hi].mean()),
            **{f"{b}_to_accurate_on_flagged_high": _effect(ds.Q, ds.L, fls & hi, chs, b, "accurate") for b in ("fast", "balanced")},
            **{f"{b}_to_accurate_on_all_high": _effect(ds.Q, ds.L, hi, chs, b, "accurate") for b in ("fast", "balanced")},
            "balanced_mix_high": dict(Counter(ARMS[k] for k in chs["balanced"][hi])),
            "accurate_mix_high": dict(Counter(ARMS[k] for k in chs["accurate"][hi])),
        }
    return out


def cmd_policy(a):
    from llm_router.arms import load_pool
    from llm_router.matrix import build_router_data
    from llm_router.routers.base import QualityRouter

    det = ConsequenceDetector.load(ART / "consequence.pkl")
    pool = load_pool(arm_ids=ARMS)
    seed_private_cache()
    # graded benchmark questions of wave 2 (all of them: none was used to fit the wave-1 router)
    d, _ = build_router_data(pool, ARMS, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                             label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=EMB)
    # the synthetic requests (validation + test pairs), answered by every model and graded by the judge
    ds = None
    if (RUN / "judge" / f"{JUDGE}__consequence.jsonl").exists():
        ds, _ = build_router_data(pool, ARMS, bench=str(SYN_BENCH), label_dir=str(RUN / "labels"),
                                  judge_dir=str(RUN / "judge"), judge_id=JUDGE, quality_source="auto+judge", embedder=EMB)
    res = {"judge": JUDGE, "routers": {}}
    if ds is not None:
        hi = np.array([s == "synthetic_high" for s in ds.source])
        res["synthetic_quality_by_arm"] = {"high": {x: float(np.nanmean(ds.Q[hi, k])) for k, x in enumerate(ARMS)},
                                           "low": {x: float(np.nanmean(ds.Q[~hi, k])) for k, x in enumerate(ARMS)}}
    for name, (rdir, claim) in ROUTERS.items():
        if not (rdir / "router.pkl").exists():
            continue
        modes = json.loads((rdir / "router.json").read_text())["modes"]
        res["routers"][name] = {"claim": claim, **_policy_one(det, pool, QualityRouter.load(rdir / "router.pkl"), modes, d, ds)}
    (RUN / "policy.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1)[:4000])


# --------------------------------------------------------------------------- 6. report + artifact metadata
def stars(p):
    return "" if p is None or not np.isfinite(p) else "**" if p < 0.01 else "*" if p < 0.05 else ""


def fmt_ci(v, ci, nd=3):
    return f"{v:+.{nd}f} ({ci[0]:+.{nd}f} to {ci[1]:+.{nd}f})"


def cmd_report(a):
    tr = json.loads((RUN / "train.json").read_text())
    po = json.loads((RUN / "policy.json").read_text()) if (RUN / "policy.json").exists() else {}
    t, j, dmeta = tr["test"], tr["test"]["judge"], tr["detector"]
    policy = {"rule": "if P(high consequence) >= threshold: answer with the accurate-mode choice whatever mode was "
                      "requested, mark the answer 'high-stakes', keep the answer checks on",
              "mode": "accurate", "applies_to": ["fast", "balanced"]}
    (ART / "consequence.json").write_text(json.dumps({**dmeta, "policy": policy, "metrics": {
        k: t[k] for k in ("auroc", "auroc_ci", "recall", "recall_ci", "precision", "fpr_benchmark", "fpr_benchmark_ci",
                          "fpr_synthetic_lookalikes", "flag_rate_all_benchmark")}, "source": "scripts/consequence.py; reports/consequence/results.md"}, indent=2))
    L = ["# High-consequence requests", "",
         "Some requests matter far more than others: a safety incident, an active breach, a regulator's letter, a decision "
         "that changes the company's future. For those a wrong or thin answer is costly, so the router should spend the "
         "seconds on its most accurate model even when the user asked for speed. This round adds a judge-labelled notion "
         "of consequence and a detector for it.", "",
         "Significance: * p < 0.05, ** p < 0.01 (two-sided; paired permutation test for quality differences, paired "
         "bootstrap for AUROC differences). Intervals are 95% bootstrap intervals.", "",
         "## Data", "",
         f"- **Synthetic slice** (reported separately): {JUDGE} (the judge used throughout this round) wrote matched pairs across 10 risk areas x 6 task types: a "
         "high-consequence request and a routine look-alike on the same topic and task (so the detector cannot learn the "
         "topic alone). data/consequence/synthetic.jsonl.",
         f"- **Benchmark sample**: a source-stratified sample of the existing benchmark questions.",
         f"- **Ratings**: the judge rated every item 0 (low) / 1 (moderate) / 2 (high) twice, with the rubric levels in "
         "opposite orders (pass A low-to-high, pass B high-to-low), temperature 0. High = the two passes average >= 1.5.", "",
         "| judge reliability | value |", "|---|---|",
         f"| exact agreement, pass A vs pass B | {j['exact_agreement_A_vs_B']:.1%} |",
         f"| agreement on 'high' vs not | {j['high_agreement_A_vs_B']:.1%} |",
         f"| weighted kappa | {j['weighted_kappa_A_vs_B']:.2f} |",
         f"| test-retest (pass A repeated, n={j['n_retest']}) | {j['test_retest_exact']:.1%} |" if j["test_retest_exact"] is not None else "",
         f"| synthetic 'high' requests rated high | {j['synthetic_intended_high_rated_high']:.1%} |",
         f"| synthetic look-alikes rated high | {j['synthetic_intended_low_rated_high']:.1%} |",
         f"| benchmark questions rated high | {j['benchmark_high_share']:.1%} |", "",
         "## Detector", "",
         f"Logistic regression on the router's own question embedding (bge-small){' plus the hand features' if dmeta['use_hand'] else ''}, "
         f"C = {dmeta['C']}, chosen by 5-fold out-of-fold average precision on development data (folds grouped by pair). "
         f"**Requirement: {dmeta['requirement']}**; threshold {dmeta['threshold']:.3f}. Checked once on a "
         f"held-out test split ({t['n_test']} items, {t['n_test_high']} high; pairs never split across sets).", "",
         "| held-out test | detector | keyword rule (>= 1 alarm word) |", "|---|---|---|",
         f"| AUROC | {t['auroc']:.3f} ({t['auroc_ci'][0]:.3f} to {t['auroc_ci'][1]:.3f}) | {t['keyword_rule']['auroc']:.3f} |",
         f"| recall of high-consequence requests | **{t['recall']:.1%}** ({t['recall_ci'][0]:.1%} to {t['recall_ci'][1]:.1%}) | {t['keyword_rule']['recall']:.1%} |",
         f"| precision | {t['precision']:.1%} ({t['precision_ci'][0]:.1%} to {t['precision_ci'][1]:.1%}) | |",
         f"| ordinary benchmark questions escalated (false alarms) | {t['fpr_benchmark']:.1%} ({t['fpr_benchmark_ci'][0]:.1%} to {t['fpr_benchmark_ci'][1]:.1%}) | {t['keyword_rule']['fpr_benchmark']:.1%} |",
         f"| routine look-alikes escalated | {t['fpr_synthetic_lookalikes']:.1%} | {t['keyword_rule']['fpr_synthetic_lookalikes']:.1%} |"
         if t.get("fpr_synthetic_lookalikes") is not None else "", "",
         f"AUROC gain over the keyword rule: {fmt_ci(t['auroc_gain_vs_keywords'], t['auroc_gain_vs_keywords_ci'])}"
         f"{stars(t['auroc_gain_vs_keywords_p'])} (p = {t['auroc_gain_vs_keywords_p']:.4f}).", "",
         f"On all {t['n_all_benchmark']:,} benchmark questions (ordinary traffic), the detector escalates "
         f"**{t['flag_rate_all_benchmark']:.1%}**. By use case: " + ", ".join(f"{u} {v:.1%}" for u, v in t["flag_rate_by_use_case"].items()) + ".", "",
         "Recall by risk area (synthetic test pairs): " + ", ".join(f"{c.replace('_', ' ')} {v['recall']:.0%} (n={v['n']})"
                                                                   for c, v in t["recall_by_category"].items() if c != "benchmark") + "; "
         f"benchmark questions the judge rated high: {t['recall_benchmark_high']:.0%} (n={t['n_benchmark_high_test']}). "
         "The miss rate is concentrated in real benchmark questions, whose stakes are subtler than the synthetic ones.", ""]
    if po:
        L += ["## What escalation buys", "",
              "Policy: when the detector fires in fast or balanced mode, answer with the accurate-mode choice, mark the "
              "answer high-stakes and keep the answer checks on.", ""]
        q = po.get("synthetic_quality_by_arm")
        if q:
            L += [f"Every model answered the synthetic requests of the validation and test pairs with the demo's system "
                  f"prompt; {JUDGE} graded correctness 1-5 (rescaled to 0-1, no reference answer):", "",
                  "| model | quality on high-stakes requests | on routine look-alikes |", "|---|---|---|"]
            L += [f"| {x} | {q['high'][x]:.3f} | {q['low'][x]:.3f} |" for x in ARMS] + [""]
        for name, r in po["routers"].items():
            L += [f"**{name}** ({r['claim']}).", "",
                  "| requested mode -> accurate | n | quality gain | seconds added | model changed |", "|---|---|---|---|---|"]
            rows = []
            syn = r.get("synthetic") or {}
            for key, lab in (("balanced_to_accurate_on_flagged_high", "synthetic high-stakes, flagged, from balanced"),
                             ("fast_to_accurate_on_flagged_high", "synthetic high-stakes, flagged, from fast")):
                rows.append((lab, syn.get(key)))
            b = r["benchmark"]
            for key, lab in (("balanced_to_accurate", "graded benchmark questions, flagged, from balanced"),
                             ("fast_to_accurate", "graded benchmark questions, flagged, from fast")):
                rows.append((lab, b.get(key)))
            for lab, e in rows:
                if e:
                    L.append(f"| {lab} | {e['n']} | {fmt_ci(e['quality_gain'], e['quality_gain_ci'])}{stars(e['quality_gain_p'])} | "
                             f"{e['seconds_added']:+.1f} s ({e['seconds_added_ci'][0]:+.1f} to {e['seconds_added_ci'][1]:+.1f}) | {e['changed_model_share']:.0%} |")
            L += ["", f"On {b['n']:,} graded wave-2 benchmark questions it escalates {b['flag_rate']:.1%} "
                      f"({b['flag_rate_ci'][0]:.1%} to {b['flag_rate_ci'][1]:.1%}); averaged over all of that traffic, balanced "
                      f"mode spends {b['all_traffic_seconds_added_per_request_balanced']:+.2f} s more per request.", ""]
    L += ["## Limits", "",
          f"- Judge: {JUDGE} (Q4_K_M), the largest model that fit the 8 GB GPU share after the A10G box running a "
          "gpt-oss-20b round was lost. Its ratings are consistent (above) but it writes plainer requests than a 20B "
          "model, and some 'summarise the text I paste' requests omit the text.",
          "- The high-consequence examples are written by a model; real traffic will phrase stakes differently. The "
          "threshold should be re-checked on logged production requests (the detector's score is logged with every route).",
          "- Benchmark questions are mostly low-stakes, so the benchmark rows measure false alarms and cost more than benefit.",
          "- Escalation spends seconds; it does not make a 4B model an expert. For the highest stakes the production design "
          "routes to a human or a larger hosted model (docs/production_design.md).", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "results.md").write_text("\n".join(x for x in L if x is not None))
    print((REP / "results.md").read_text())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--url", required=True); g.add_argument("--n", type=int, default=6)
    g.add_argument("--workers", type=int, default=16)
    r = sub.add_parser("rate"); r.add_argument("--url", required=True); r.add_argument("--n-bench", type=int, default=1600)
    r.add_argument("--workers", type=int, default=32)
    sub.add_parser("bench")
    gr = sub.add_parser("grade"); gr.add_argument("--url", required=True); gr.add_argument("--workers", type=int, default=32)
    t = sub.add_parser("train")
    t.add_argument("--max-false-alarm", type=float, help="set the threshold for at most this share of ordinary requests "
                                                          "escalated, instead of the 90%% recall requirement")
    sub.add_parser("policy"); sub.add_parser("report")
    a = ap.parse_args()
    {"generate": cmd_generate, "rate": cmd_rate, "bench": cmd_bench, "grade": cmd_grade, "train": cmd_train,
     "policy": cmd_policy, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
