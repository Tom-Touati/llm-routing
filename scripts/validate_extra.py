"""Extra validation beyond the test split. Uses the packaged artifact (artifacts/router/).

  fresh   blind fresh set (data/fresh_set.jsonl, labelled + judged like the benchmark):
          ours vs basic vs no routing; curves, bootstrap gain, modes
  h2h     head-to-head: prompts where ours and basic pick different arms (each in its own
          'balanced' mode) -> a large judge compares the two answers blind, in both orders
  flips   routing stability under paraphrase (data/paraphrases.jsonl), ours vs basic

  python scripts/validate_extra.py fresh
  python scripts/validate_extra.py h2h --url http://127.0.0.1:8099 --judge-id mistral-small-3.2-24b --sets test fresh
  python scripts/validate_extra.py flips
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval import curves as C  # noqa: E402
from llm_router.eval.stats import ci, stratified_bootstrap_weights  # noqa: E402
from llm_router.features import Embedder, hand_features  # noqa: E402
from llm_router.io_utils import read_jsonl, write_jsonl  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.modes_fit import evaluate_modes  # noqa: E402
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency  # noqa: E402
from llm_router.routers import ArmMeanRouter  # noqa: E402
from llm_router.routers.base import QualityRouter, RouterData  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402

ART = ROOT / "artifacts" / "router"


def load_art():
    meta = json.loads((ART / "router.json").read_text())
    return meta, QualityRouter.load(ART / "router.pkl"), QualityRouter.load(ART / "basic.pkl")


def choices(router, data, pool, mode: ModeConfig):
    pred = router.predict(data)
    lat = predicted_latency(pool, data.arm_ids, data.prompt_tokens, pred.tokens)
    mask = arm_mask(mode, data.arm_ids, [pool.arm(a).deep_capable for a in data.arm_ids])
    return decide(mode, pred, lat, mask)


def cmd_fresh(a):
    meta, ours, basic = load_art()
    pool = load_pool(arm_ids=meta["arm_ids"])
    data, _ = build_router_data(pool, meta["arm_ids"], bench=ROOT / "data" / "fresh_set.jsonl")
    full, _ = build_router_data(pool, meta["arm_ids"])
    nr = ArmMeanRouter().fit(full)
    lo, hi = C.latency_range(C.single_arm_policies(data.Q, data.L, data.arm_ids))
    fams = {"ours": ours, "basic": basic, "no_routing": nr}
    ps = {}
    for f, r in fams.items():
        pred = r.predict(data)
        lat = predicted_latency(pool, data.arm_ids, data.prompt_tokens, pred.tokens)
        ps[f] = C.sweep_tradeoff(f, pred.q, lat, data.Q, data.L)
    W = stratified_bootstrap_weights(data.use_case, B=1000, seed=0)
    auc = lambda p, w=None: C.path_area(*C.path_curve(p, w)[:2], lo, hi)
    boot = {f: np.array([auc(p, W[b]) for b in range(len(W))]) for f, p in ps.items()}
    res = {"n": len(data), "auc": {f: auc(p) for f, p in ps.items()},
           "gain_vs_basic": float(auc(ps["ours"]) - auc(ps["basic"])), "gain_vs_basic_ci": ci(boot["ours"] - boot["basic"]),
           "gain_vs_no_routing": float(auc(ps["ours"]) - auc(ps["no_routing"])), "gain_vs_no_routing_ci": ci(boot["ours"] - boot["no_routing"]),
           "single_arms": {a_: float(np.nanmean(data.Q[:, i])) for i, a_ in enumerate(data.arm_ids)},
           "modes_ours": evaluate_modes(ours, data, pool, {k: ModeConfig(**v) for k, v in meta["modes"].items()}),
           "modes_basic": evaluate_modes(basic, data, pool, {k: ModeConfig(**v) for k, v in meta["basic_modes"].items()}),
           "curves": {f: dict(zip(("lat", "q"), [x.tolist() for x in C.path_curve(p)[:2]])) for f, p in ps.items()}}
    out = ROOT / "reports" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "fresh.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ("curves", "modes_ours", "modes_basic")}, indent=1, default=float))


H2H_SYSTEM = """You compare two AI assistant answers to the same request. Decide which answer is better for the
user: correctness first, then completeness, then clarity. Length alone is not a merit.
Reply with only JSON: {"winner": "A" | "B" | "tie", "reason": "<one sentence>"}"""


def _verdict(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    m = re.search(r'"winner"\s*:\s*"(A|B|tie)"', text, re.I)
    return m.group(1).upper() if m else None


def cmd_h2h(a):
    from llm_router.backends import ServerBackend

    meta, ours, basic = load_art()
    pool = load_pool(arm_ids=meta["arm_ids"])
    be = ServerBackend(a.url)
    outputs = {}
    for arm in meta["arm_ids"]:
        for g in read_jsonl(ROOT / "runs" / "labels" / f"{arm}.jsonl"):
            outputs[(g["prompt_id"], arm)] = g["text"]
    jobs = []
    for s in a.sets:
        bench = ROOT / "data" / ("fresh_set.jsonl" if s == "fresh" else "benchmark.jsonl")
        data, meta_df = build_router_data(pool, meta["arm_ids"], bench=bench)
        if s == "test":
            split = split_assign(data.ids, [f"{u}|{x}" for u, x in zip(data.use_case, data.source)], seed=13)
            data = data.subset(np.flatnonzero(split == "test"))
        mode_o = ModeConfig(**meta["modes"][a.mode])
        mode_b = ModeConfig(**meta["basic_modes"][a.mode])
        co, cb = choices(ours, data, pool, mode_o), choices(basic, data, pool, mode_b)
        diff = np.flatnonzero(co != cb)
        recs = {r["id"]: r for r in read_jsonl(bench)}
        for i in diff:
            pid = data.ids[i]
            jobs.append((s, pid, recs[pid]["user"], data.arm_ids[co[i]], data.arm_ids[cb[i]],
                         float(data.L[i, co[i]]), float(data.L[i, cb[i]]), data.use_case[i]))
    print(f"{len(jobs)} prompts where the routers disagree")

    def judge(job):
        s, pid, user, ao, ab, lo_, lb = job[:7]
        res = {}
        for order in ("ours_first", "basic_first"):
            A, B = (outputs[(pid, ao)], outputs[(pid, ab)]) if order == "ours_first" else (outputs[(pid, ab)], outputs[(pid, ao)])
            msg = f"REQUEST:\n{user[:5000]}\n\nANSWER A:\n{A[:3500]}\n\nANSWER B:\n{B[:3500]}"
            v = None
            for _ in range(2):
                try:
                    v = _verdict(be.generate([{"role": "system", "content": H2H_SYSTEM}, {"role": "user", "content": msg}],
                                             max_tokens=2048, temperature=0.0, logprobs=False,
                                             template_kwargs={"reasoning_effort": "low"}).text)
                except Exception:
                    v = None
                if v:
                    break
            if v in ("A", "B"):
                v = ("ours" if v == "A" else "basic") if order == "ours_first" else ("basic" if v == "A" else "ours")
            res[order] = v or "error"
        votes = [res["ours_first"], res["basic_first"]]
        final = "ours" if votes.count("ours") == 2 else "basic" if votes.count("basic") == 2 else "tie"
        return {"set": s, "prompt_id": pid, "use_case": job[7], "ours_arm": ao, "basic_arm": ab, "ours_latency_s": lo_,
                "basic_latency_s": lb, **res, "final": final}

    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(judge, jobs))
    out = ROOT / "reports" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"h2h_{a.judge_id}_{a.mode}.jsonl", rows)
    summ = {}
    for s in a.sets + ["all"]:
        rs = [r for r in rows if s == "all" or r["set"] == s]
        if not rs:
            continue
        f = np.array([r["final"] for r in rs])
        win, loss, tie = (f == "ours").mean(), (f == "basic").mean(), (f == "tie").mean()
        rng = np.random.default_rng(0)
        bs = [(lambda g: (g == "ours").mean() - (g == "basic").mean())(f[rng.integers(0, len(f), len(f))]) for _ in range(2000)]
        consistent = np.mean([r["ours_first"] == r["basic_first"] for r in rs])
        summ[s] = {"n_disagreements": len(rs), "ours_wins": win, "basic_wins": loss, "ties": tie,
                   "net_win_rate": win - loss, "net_win_ci": ci(np.array(bs)), "order_consistency": consistent,
                   "mean_latency_ours_s": float(np.mean([r["ours_latency_s"] for r in rs])),
                   "mean_latency_basic_s": float(np.mean([r["basic_latency_s"] for r in rs]))}
    (out / f"h2h_{a.judge_id}_{a.mode}.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


def cmd_flips(a):
    meta, ours, basic = load_art()
    pool = load_pool(arm_ids=meta["arm_ids"])
    rows = list(read_jsonl(ROOT / "data" / "paraphrases.jsonl"))
    emb = Embedder(meta["embedder"]["name"], meta["embedder"]["backend"])

    def mk(texts):
        return RouterData(ids=np.arange(len(texts)), texts=texts, use_case=np.array(["?"] * len(texts)),
                          source=np.array(["?"] * len(texts)), emb=emb.encode(texts), hand=hand_features(texts),
                          prompt_tokens=np.array([len(t) / 3.6 + 30 for t in texts]), arm_ids=meta["arm_ids"])

    orig = mk([r["original"] for r in rows])
    res = {}
    for name, r, modes in (("ours", ours, meta["modes"]), ("basic", basic, meta["basic_modes"])):
        res[name] = {}
        for mname in ("fast", "balanced", "accurate"):
            m = ModeConfig(**modes[mname])
            c0 = choices(r, orig, pool, m)
            flips = []
            for k in range(2):
                texts = [x["paraphrases"][k] if len(x["paraphrases"]) > k else x["original"] for x in rows]
                flips.append(choices(r, mk(texts), pool, m) != c0)
            fr = np.mean(flips)
            res[name][mname] = {"flip_rate": float(fr), "n": len(rows)}
    out = ROOT / "reports" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "flips.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fresh")
    h = sub.add_parser("h2h")
    h.add_argument("--url", required=True)
    h.add_argument("--judge-id", required=True)
    h.add_argument("--sets", nargs="+", default=["test", "fresh"])
    h.add_argument("--mode", default="balanced")
    h.add_argument("--workers", type=int, default=16)
    sub.add_parser("flips")
    a = ap.parse_args()
    {"fresh": cmd_fresh, "h2h": cmd_h2h, "flips": cmd_flips}[a.cmd](a)


if __name__ == "__main__":
    main()
