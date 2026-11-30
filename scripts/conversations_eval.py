"""Routing modes judged on real conversations: the test half of data/conversations (scripts/conversations_round.py).

  python scripts/conversations_eval.py [--artifact artifacts/router]   -> reports/conversations/results.{json,md}

Quality: the judge's grade of each model's reply (mean of the two rubric orders, scaled to 0-1). Seconds: each model's
measured prompt and answer tokens on the reference CPU profile, the seconds every evaluation here uses. Policies:
  - always one model;
  - the shipped engine (RouterEngine: the no-task and high-stakes gates, the unfamiliar-question fallback and the
    hallucination penalty all apply), fast and balanced modes;
  - balanced with the time penalty per doubling of the wait: ModeConfig(time_curve="log_ratio", per_doubling=k).
Paired bootstrap over messages, stratified by source and length; * p < 0.05, ** p < 0.01.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import fields
from functools import lru_cache

import numpy as np

from llm_router.arms import load_pool
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.io_utils import read_jsonl, repo_path
from llm_router.policy import ModeConfig

ARMS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]
KS = [0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.2]
BINS = ["very_short", "short", "medium", "long"]
RUN = repo_path("runs", "conversations")
OUT = repo_path("reports", "conversations")
B = 2000


def stars(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def table():
    """Test-half messages with every model's reply graded in both orders: Q (n, 5) in 0-1, S (n, 5) seconds."""
    conv = {r["id"]: r for r in read_jsonl(repo_path("data", "conversations", "conversations.jsonl")) if r["split"] == "test"}
    grades: dict[tuple, dict] = {}
    agree = []
    for r in read_jsonl(RUN / "judge" / "qwen3-8b__replies.jsonl"):
        grades.setdefault((r["prompt_id"], r["arm"]), {})[r["pass"]] = r["score"]
    pool = load_pool(arm_ids=ARMS)
    labels = {a: {r["prompt_id"]: r for r in read_jsonl(RUN / "labels" / f"{a}.jsonl")} for a in ARMS}
    ids, Q, S, T = [], [], [], []
    for pid in sorted(conv):
        g = [grades.get((pid, a), {}) for a in ARMS]
        if not all("A" in x and "B" in x for x in g) or not all(pid in labels[a] for a in ARMS):
            continue
        ids.append(pid)
        Q.append([((x["A"] + x["B"]) / 2 - 1) / 4 for x in g])
        agree += [abs(x["A"] - x["B"]) for x in g]
        lab = [labels[a][pid] for a in ARMS]
        S.append([float(pool.profile_for_arm(a).latency(np.array([l["prompt_tokens"]]), np.array([l["completion_tokens"]]))[0])
                  for a, l in zip(ARMS, lab)])
        T.append([l["completion_tokens"] for l in lab])
    return ([conv[i] for i in ids], np.array(Q), np.array(S), np.array(T, float), np.array(agree),
            sum(1 for r in conv.values()))


def summarise(ch, Q, S, W, ref=None):
    r = np.arange(len(ch))
    q, s = Q[r, ch], S[r, ch]
    out = {"quality": float(q.mean()), "seconds": float(s.mean()),
           "mix": {a: float((ch == k).mean()) for k, a in enumerate(ARMS)}}
    for name, other in (ref or {}).items():
        oq, os_ = Q[r, other], S[r, other]
        dq, ds = (W @ (q - oq)) / W.sum(1), (W @ (s - os_)) / W.sum(1)
        p = float(min(1.0, 2 * min((dq <= 0).mean(), (dq >= 0).mean())))
        ps = float(min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean())))
        out[f"vs_{name}"] = {"dq": float((q - oq).mean()), "dq_ci": [float(np.quantile(dq, .025)), float(np.quantile(dq, .975))],
                             "p": p, "ds": float((s - os_).mean()),
                             "ds_ci": [float(np.quantile(ds, .025)), float(np.quantile(ds, .975))], "ps": ps}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default=str(repo_path("artifacts", "router")))
    ap.add_argument("--also", nargs="*", default=[],
                    help="router.json files whose balanced setting is evaluated as well (e.g. a new setting not yet built)")
    a = ap.parse_args()
    rows, Q, S, T, agree, n_test = table()
    n = len(rows)
    strata = np.array([f"{r['source']}|{r['length_bin']}" for r in rows])
    W = stratified_bootstrap_weights(strata, B=B, seed=0)
    texts = [r["user"] for r in rows]

    from llm_router.serve.engine import RouterEngine
    eng = RouterEngine(a.artifact)
    eng.features = lru_cache(maxsize=None)(eng.features)
    pick = lambda mode: np.array([ARMS.index(eng.route(t, mode).arm) for t in texts])
    shipped_modes = {m: eng.modes[m] for m in ("fast", "balanced")}
    policies, notes = {}, {}
    for k, arm in enumerate(ARMS):
        policies[f"always {arm}"] = np.full(n, k)
    reasons = [eng.route(t, "balanced").explanation.reason for t in texts]
    notes["balanced_reasons"] = dict(Counter(reasons).most_common(8))
    policies["shipped fast"] = pick("fast")
    policies["shipped balanced"] = pick("balanced")
    has_log = {"time_curve", "per_doubling"} <= {f.name for f in fields(ModeConfig)}
    if has_log:
        for kk in KS:
            eng.modes["balanced"] = ModeConfig("balanced", "tradeoff", time_curve="log_ratio", per_doubling=kk)
            policies[f"balanced, {kk:.2f} per doubling"] = pick("balanced")
        eng.modes["balanced"] = shipped_modes["balanced"]
        for path in a.also:
            cfg = json.loads(open(path, encoding="utf-8").read())["modes"]["balanced"]
            known = {f.name for f in fields(ModeConfig)}
            eng.modes["balanced"] = ModeConfig(**{k: v for k, v in cfg.items() if k in known})
            label = (f"new balanced ({cfg.get('per_doubling', 0):.2f} per doubling"
                     + (f" + {cfg['lam']:.2f}/s beyond {cfg['beyond_s']:.0f} s" if cfg.get("beyond_s") is not None else "") + ")")
            policies[label] = pick("balanced")
            notes.setdefault("also", {})[label] = cfg
        eng.modes["balanced"] = shipped_modes["balanced"]
    else:
        notes["candidates"] = "ModeConfig has no time_curve/per_doubling yet: candidate settings skipped"
    ref = {"shipped balanced": policies["shipped balanced"], "always qwen3-4b": policies["always qwen3-4b"]}
    res = {"n_test_messages": n_test, "n_fully_graded": n, "artifact": a.artifact,
           "shipped_modes": {m: c.to_dict() for m, c in shipped_modes.items()},
           "judge_agreement": {"exact": float((agree == 0).mean()), "within_one": float((agree <= 1).mean()), "n": int(len(agree))},
           "by_source": dict(Counter(r["source"] for r in rows)), "by_bin": dict(Counter(r["length_bin"] for r in rows)),
           "models": {arm: {"quality": float(Q[:, k].mean()), "seconds": float(S[:, k].mean()),
                            "answer_tokens": float(T[:, k].mean())} for k, arm in enumerate(ARMS)},
           "policies": {}, "by_length": {}, "notes": notes}
    for name, ch in policies.items():
        res["policies"][name] = summarise(ch, Q, S, W, {k: v for k, v in ref.items() if k != name})
        res["by_length"][name] = {}
        for b in BINS:
            m = np.array([r["length_bin"] == b for r in rows])
            if m.sum():
                r_ = np.flatnonzero(m)
                res["by_length"][name][b] = {"n": int(m.sum()), "quality": float(Q[r_, ch[m]].mean()),
                                             "seconds": float(S[r_, ch[m]].mean()), "to_4b": float((ch[m] == 2).mean())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    write_md(res)


def write_md(res):
    P = res["policies"]
    sb = P["shipped balanced"]
    L = ["# Routing on real conversations", "",
         f"Real first messages people typed into chat assistants (OpenAssistant oasst2 and WildChat-1M; "
         f"data/conversations/, scripts/conversations_round.py). Test half: {res['n_test_messages']} messages, "
         f"{res['n_fully_graded']} with every model's reply graded. Quality: a Qwen3-8B judge's grade of the reply "
         "without a reference answer (rubric levels in both orders, mean scaled to 0-1). Seconds: the measured prompt and "
         "answer tokens of each reply on the reference CPU profile. Paired bootstrap over messages stratified by source "
         "and length; * p < 0.05, ** p < 0.01.", "",
         f"Judge consistency (two rubric orders): exact agreement {res['judge_agreement']['exact']:.0%}, within one point "
         f"{res['judge_agreement']['within_one']:.0%} (n = {res['judge_agreement']['n']:,} replies).", "",
         "## Each model", "", "| model | quality | seconds | answer tokens |", "|---|---|---|---|"]
    L += [f"| {a} | {m['quality']:.3f} | {m['seconds']:.1f} | {m['answer_tokens']:.0f} |" for a, m in res["models"].items()]
    L += ["", "## Policies", "",
          "| policy | quality | seconds | to 4B | vs shipped balanced: quality | seconds | vs always 4B: quality | seconds | mix (0.6B / 1.7B / 4B / coder / granite) |",
          "|---|---|---|---|---|---|---|---|---|"]

    def d(v, key="vs_shipped balanced"):
        x = v.get(key)
        if not x:
            return "", ""
        return (f"{x['dq']:+.3f}{stars(x['p'])} [{x['dq_ci'][0]:+.3f}, {x['dq_ci'][1]:+.3f}]",
                f"{x['ds']:+.1f}{stars(x['ps'])}")
    for name, v in P.items():
        a1, a2 = d(v)
        b1, b2 = d(v, "vs_always qwen3-4b")
        mix = " / ".join(f"{v['mix'][a]:.0%}" for a in ARMS)
        L.append(f"| {name} | {v['quality']:.3f} | {v['seconds']:.1f} | {v['mix']['qwen3-4b']:.0%} | {a1} | {a2} | {b1} | {b2} | {mix} |")
    L += ["", "## By message length (quality / seconds / share sent to the 4B)", "",
          "| policy | " + " | ".join(f"{b} (n = {res['by_length']['shipped balanced'].get(b, {}).get('n', 0)})" for b in BINS) + " |",
          "|---|" + "---|" * len(BINS)]
    for name, v in res["by_length"].items():
        L.append(f"| {name} | " + " | ".join(f"{v[b]['quality']:.2f} / {v[b]['seconds']:.1f} / {v[b]['to_4b']:.0%}" if b in v else ""
                                           for b in BINS) + " |")
    L += ["", f"Shipped balanced's reasons: " + "; ".join(f"{k} ({c})" for k, c in res["notes"]["balanced_reasons"].items())]
    if "candidates" in res["notes"]:
        L += ["", res["notes"]["candidates"]]
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
