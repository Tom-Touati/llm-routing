"""Demo-like evaluation: questions go through the real demo path (RouterEngine.route with the shipped artifact), and a
strong agent judges every model's answer blind, so the routing ratios can be computed with judge scores too.

  python scripts/demo_eval.py sample [--n 120]   stratified sample of fresh_test (+ data/fresh_set_agent.jsonl if labelled)
  python scripts/demo_eval.py route              route each sampled question in every mode (shipped router + basic router)
  python scripts/demo_eval.py pack [--batch 20]  blind judge packets: every arm's answer, shuffled, model names hidden
  (Claude subagents grade the packets -> reports/eval_framework/demo/judge_out/<batch>.jsonl)
  python scripts/demo_eval.py merge              unblind, attach judge_q, agent-judge vs auto-grader agreement

Then: python scripts/eval_framework.py --decisions reports/eval_framework/demo/decisions_shipped.jsonl --name demo_shipped
          --reference reports/eval_framework/demo/decisions_basic.jsonl --engine [--quality judge]

Answers are the labelled generations (benchmark system prompt + the question, greedy), i.e. what each model says to
that exact request; routing uses only the question text, exactly as the demo does.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.io_utils import read_jsonl, write_jsonl  # noqa: E402

D = ROOT / "reports" / "eval_framework" / "demo"
ARMS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]
SETS = {  # name -> (bench, label dir, split filter)
    "fresh_test": ("benchmark_more.jsonl", "labels_more", "fresh_test"),
    "fresh_agent": ("fresh_set_agent.jsonl", "labels_fresh_agent", None),
    "wave1_plumbing": ("benchmark.jsonl", "labels", None),   # pipeline test only: the shipped router was trained on these
}


def h(x):
    return hashlib.sha1(f"demo_eval:{x}".encode()).hexdigest()


def load_set(name):
    """RouterData (Q auto-graded where available, L = CPU profile x actual tokens) for one question set."""
    from llm_router.arms import load_pool
    from llm_router.matrix import build_router_data

    bench, ldir, _ = SETS[name]
    if not (ROOT / "data" / bench).exists() or not (ROOT / "runs" / ldir).exists():
        return None
    pool = load_pool(arm_ids=ARMS)
    d, _ = build_router_data(pool, ARMS, bench=str(ROOT / "data" / bench), label_dir=str(ROOT / "runs" / ldir),
                             quality_source="auto_only", embedder=("BAAI/bge-small-en-v1.5", "fastembed"), require_complete=False)
    have = np.isfinite(d.T).all(1) if d.T is not None else np.ones(len(d), bool)   # every arm answered
    return d.subset(np.flatnonzero(have))


def cmd_sample(a):
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    d = load_set("fresh_test")
    ids = [i for i in d.ids if split.get(i) == "fresh_test" and np.isfinite(d.Q[list(d.ids).index(i)]).all()]
    by = defaultdict(list)
    src = dict(zip(d.ids, d.source))
    for i in ids:
        by[src[i]].append(i)
    per = max(1, a.n // len(by))
    pick = []
    for s in sorted(by):
        pick += sorted(by[s], key=h)[:per]
    pick += sorted(set(ids) - set(pick), key=h)[: max(0, a.n - len(pick))]
    D.mkdir(parents=True, exist_ok=True)
    (D / "sample_fresh_test.txt").write_text("\n".join(pick) + "\n")
    print(f"fresh_test sample: {len(pick)} ({dict(Counter(src[i] for i in pick))})")
    fa = load_set("fresh_agent")
    if fa is not None:
        (D / "sample_fresh_agent.txt").write_text("\n".join(fa.ids) + "\n")
        print(f"fresh_agent: {len(fa)} questions with all arms answered")
    else:
        print("fresh_agent: not labelled yet (runs/labels_fresh_agent missing)")


def sample_rows(only=None):
    out = []
    for name in (only or SETS):
        f = D / f"sample_{name}.txt"
        if not f.exists():
            continue
        want = [l.strip() for l in open(f) if l.strip()]
        d = load_set(name)
        pos = {i: k for k, i in enumerate(d.ids)}
        out.append((name, d, [pos[i] for i in want if i in pos]))
    return out


def cmd_route(a):
    from llm_router.serve.engine import RouterEngine

    eng = RouterEngine()
    assert eng.arm_ids == ARMS, eng.arm_ids
    modes = [m for m, c in eng.modes.items() if c.kind != "depth"]  # deep switches to thinking variants (not labelled)
    eng.route("warm-up question about the travel policy", "balanced", with_basic=True)  # load embedder + router once
    shipped, basic = [], []
    for name, d, idx in sample_rows(a.sets):
        recs = {r["id"]: r for r in read_jsonl(ROOT / "data" / SETS[name][0]) if r["id"] in set(d.ids[idx])}
        for i in idx:
            pid = str(d.ids[i])
            text = recs[pid]["user"]
            ch, chb, ms, pq, pl = {}, {}, [], None, None
            for m in modes:
                r = eng.route(text, m, with_basic=True)
                ch[m], chb[m] = r.arm, r.basic_arm
                ms.append(r.route_ms)
                if m == "balanced":
                    pq, pl = r.explanation.q, r.explanation.latency_s
            base = {"prompt_id": pid, "set": name, "use_case": str(d.use_case[i]), "source": str(d.source[i]),
                    "true_q": {x: (None if not np.isfinite(d.Q[i, k]) else float(d.Q[i, k])) for k, x in enumerate(ARMS)},
                    "latency_s": {x: round(float(d.L[i, k]), 3) for k, x in enumerate(ARMS)}}
            shipped.append({**base, "chosen": ch, "pred_q": {x: round(v, 4) for x, v in pq.items()},
                            "pred_latency_s": {x: round(v, 2) for x, v in pl.items()}, "route_ms": float(np.median(ms))})
            basic.append({**base, "chosen": chb, "pred_q": {}})
    write_jsonl(D / "decisions_shipped.jsonl", shipped)
    write_jsonl(D / "decisions_basic.jsonl", basic)
    print(f"routed {len(shipped)} questions x {len(modes)} modes; median route {np.median([r['route_ms'] for r in shipped]):.1f} ms; "
          f"balanced choices {dict(Counter(r['chosen']['balanced'] for r in shipped))}")


def reference_text(rec):
    from llm_router.answer_space import load_golden, shot_answer
    from llm_router.judge import references_for

    try:
        s = shot_answer(rec, load_golden())
    except Exception:
        s = None
    refs = references_for(rec) or []
    g = rec.get("gold", {})
    if not refs and isinstance(g, dict) and g.get("tests"):
        refs = ["(graded by running these hidden tests)\n" + str(g.get("setup", "")) + "\n" + str(g["tests"])[:1500]]
    if s and s not in refs:
        refs = [s] + refs
    return refs[:3]


def cmd_pack(a):
    rows = list(read_jsonl(D / "decisions_shipped.jsonl"))
    recs = {}
    for b in ("benchmark.jsonl", "benchmark_more.jsonl", "fresh_set_agent.jsonl"):
        if (ROOT / "data" / b).exists():
            recs.update({r["id"]: r for r in read_jsonl(ROOT / "data" / b)})
    ans = {}
    for ldir in ("labels", "labels_more", "labels_fresh_agent"):
        for x in ARMS:
            f = ROOT / "runs" / ldir / f"{x}.jsonl"
            if f.exists():
                for g in read_jsonl(f):
                    ans[(g["prompt_id"], x)] = g
    from llm_router.data.graders import strip_thinking

    key, packets = {}, []
    letters = "ABCDE"
    for r in rows:
        pid = r["prompt_id"]
        order = sorted(ARMS, key=lambda x: h(pid + x))
        key[pid] = {letters[k]: x for k, x in enumerate(order)}
        rec = recs[pid]
        packets.append({"prompt_id": pid, "system": rec.get("system", ""), "request": rec["user"],
                        "reference_answers": reference_text(rec),
                        "answers": {letters[k]: strip_thinking(ans[(pid, x)]["text"] or "")[:3000] for k, x in enumerate(order)}})
    (D / "judge_in").mkdir(parents=True, exist_ok=True)
    (D / "judge_out").mkdir(parents=True, exist_ok=True)
    for b in range(0, len(packets), a.batch):
        (D / "judge_in" / f"batch_{b // a.batch:02d}.json").write_text(json.dumps(packets[b:b + a.batch], indent=1, ensure_ascii=False),
                                                                    encoding="utf-8")
    (D / "judge_key.json").write_text(json.dumps(key, indent=0))
    print(f"{len(packets)} questions in {(len(packets) + a.batch - 1) // a.batch} batches -> {D / 'judge_in'}")


def cmd_merge(a):
    key = json.loads((D / "judge_key.json").read_text())
    J = {}
    for f in sorted((D / "judge_out").glob("*.jsonl")):
        for r in read_jsonl(f):
            if r.get("prompt_id") in key:
                J[r["prompt_id"]] = {key[r["prompt_id"]][L]: float(v) for L, v in r["scores"].items() if L in key[r["prompt_id"]]}
    for fn in ("decisions_shipped.jsonl", "decisions_basic.jsonl"):
        rows = list(read_jsonl(D / fn))
        for r in rows:
            if r["prompt_id"] in J and len(J[r["prompt_id"]]) == len(ARMS):
                r["judge_q"] = J[r["prompt_id"]]
        write_jsonl(D / fn, rows)
    rows = [r for r in read_jsonl(D / "decisions_shipped.jsonl") if "judge_q" in r]
    # agreement with the auto-graders where both exist
    pj, pa = [], []
    for r in rows:
        for x in ARMS:
            if r["true_q"].get(x) is not None:
                pj.append(r["judge_q"][x]); pa.append(r["true_q"][x])
    pj, pa = np.array(pj), np.array(pa)
    L = ["# Agent judge vs auto-graders (demo evaluation sample)", "",
         f"{len(rows)} questions judged ({len(J)} with judge output); {len(pj)} (question, model) pairs have both scores.", ""]
    if len(pj):
        from scipy.stats import spearmanr

        bj, ba = pj >= 0.5, pa >= 0.5
        agree = float((bj == ba).mean())
        po = agree
        pe = bj.mean() * ba.mean() + (1 - bj.mean()) * (1 - ba.mean())
        kappa = (po - pe) / max(1 - pe, 1e-9)
        L += [f"- pass/fail agreement (score >= 0.5): {agree:.1%}, Cohen's kappa {kappa:.2f}",
              f"- Spearman correlation of scores: {spearmanr(pj, pa).statistic:.2f}",
              f"- mean score: judge {pj.mean():.3f}, auto {pa.mean():.3f}",
              f"- judge passes what the grader fails: {(bj & ~ba).mean():.1%}; judge fails what the grader passes: {(~bj & ba).mean():.1%}", ""]
        # per source
        L += ["| source | pairs | agreement | judge mean | auto mean |", "|---|---|---|---|---|"]
        src = [r["source"] for r in rows for x in ARMS if r["true_q"].get(x) is not None]
        for s in sorted(set(src)):
            m = np.array(src) == s
            L.append(f"| {s} | {m.sum()} | {(bj[m] == ba[m]).mean():.0%} | {pj[m].mean():.2f} | {pa[m].mean():.2f} |")
    (D / "agreement.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "route", "pack", "merge"])
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--sets", nargs="*", default=["fresh_test", "fresh_agent"])
    a = ap.parse_args()
    {"sample": cmd_sample, "route": cmd_route, "pack": cmd_pack, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
