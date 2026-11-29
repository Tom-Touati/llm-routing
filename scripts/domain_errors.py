"""Per-domain error analysis on the fresh test: where does routing lose, and would more data fix it?

  python scripts/domain_errors.py   -> reports/error_analysis/domains.{json,md}

Setup = the fresh-test protocol: train on wave 1 + wave-2 train (4,865 questions), test on the 1,584 fresh
questions (near-duplicates of training removed). Routers: the shipped family (cluster, same hyperparameters as
artifacts/router) and the shipped topic-routing baseline, both refitted on that training set; decisions in
balanced mode with the shipped settings.

Per dataset (and use case):
  regret        oracle utility minus router utility, utility = quality - lambda * seconds (lambda of balanced mode);
                0 = the router picked the best quality-for-time model for that question
  nobody        share of questions no model answers satisfactorily (tau = 1 pass/fail, 0.8 graded): the pool's
                limit, more routing data cannot help
  missed        share where the chosen model failed but another model succeeded ("cheaper" = one at most as slow)
  overspend     mean seconds wasted when a faster model would also have succeeded
  diversity     how spread the cheapest-satisfactory model is across the pool (0 = always the same model: a topic
                table is enough; 1 = spread evenly: per-question routing has something to learn)
  data slope    regret with 25% of the training data minus regret with all of it (3 seeds): > 0 means more data
                still helps this domain
  output errors per model: answers cut off at the token limit, empty, degenerate repetition, unparseable format
                (no answer letter / number / call / JSON / SQL or code syntax error), wrong function name
Diagnosis: pool-limited (nobody >= 40%), data-limited (missed-cheaper >= 15% and data slope > 0),
format-limited (the router's chosen models produce unparseable output on >= 10%), else routed well.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.experiment import concat_data  # noqa: E402
from llm_router.eval.ratios import default_tau  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency  # noqa: E402
from llm_router.routers.base import QualityRouter  # noqa: E402

ART = ROOT / "artifacts" / "router"
OUT = ROOT / "reports" / "error_analysis"


def boot_ci(d, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    if len(d) < 2:
        return [float("nan")] * 2
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def output_error(text: str, finish: str, grader: str, gd: dict, score: float) -> str | None:
    """One label per failed answer: the most mechanical cause first."""
    if score is not None and score >= 1:
        return None
    t = (text or "").strip()
    if not t:
        return "empty"
    if finish == "length":
        return "cut off (token limit)"
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    grams = Counter(tuple(t.split()[i:i + 4]) for i in range(max(0, len(t.split()) - 3)))
    if (lines and Counter(lines).most_common(1)[0][1] >= 4) or (grams and grams.most_common(1)[0][1] >= 6):
        return "repetition loop"
    gd = gd or {}
    if grader == "mc_letter" and not gd.get("pred"):
        return "format: no answer letter"
    if grader == "numeric" and gd.get("pred") is None:
        return "format: no number"
    if grader == "function_call":
        if not gd.get("n_pred"):
            return "format: no parseable call"
        if gd.get("names_ok") is False:
            return "wrong function chosen"
    if grader == "json_match" and gd.get("parsed") is False:
        return "format: invalid JSON"
    err = str(gd.get("error", ""))
    if grader in ("sql_exec", "code_exec") and re.search(r"syntax|SyntaxError|IndentationError|no code", err, re.I):
        return "format: code/SQL syntax"
    return None   # a content error (wrong answer, failing test), not a mechanical one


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
    train = concat_data(d1, d2.subset(np.flatnonzero(s2 == "train")))
    te = np.flatnonzero(s2 == "fresh_test")
    X = d2.emb[te]
    dup = np.zeros(len(X), dtype=bool)
    for s in range(0, len(X), 1024):
        dup[s:s + 1024] = (X[s:s + 1024] @ train.emb.T).max(1) >= 0.95
    test = d2.subset(te[~dup])
    n, A = len(test), len(arms)
    print(f"train {len(train)}, test {n}", flush=True)
    graders = {}
    for p in ("benchmark.jsonl", "benchmark_more.jsonl"):
        graders.update({r["id"]: r["grader"] for r in read_jsonl(ROOT / "data" / p)})
    tau = default_tau([graders[i] for i in test.ids])
    Q = np.where(np.isfinite(test.Q), test.Q, 0.0)
    L = test.L
    ok = Q >= tau[:, None]
    cfg = ModeConfig(**meta["modes"]["balanced"])
    lam = cfg.lam
    U = Q - lam * L
    deep_capable = [pool.arm(a).deep_capable for a in arms]
    mask = arm_mask(cfg, arms, deep_capable)

    def decisions(proto: QualityRouter, data):
        r = proto.clone().fit(data)
        pred = r.predict(test)
        lat = predicted_latency(pool, arms, test.prompt_tokens, pred.tokens)
        return np.asarray(decide(cfg, pred, lat, mask), int), pred

    protos = {"ours": QualityRouter.load(ART / "router.pkl"), "topic": QualityRouter.load(ART / "basic.pkl")}
    ch, preds = {}, {}
    for k, p in protos.items():
        ch[k], preds[k] = decisions(p, train)
    i = np.arange(n)
    reg = {k: U.max(1) - U[i, c] for k, c in ch.items()}

    # learning curve per domain for our router: 25% / 50% / 100% of the training data
    rng = np.random.default_rng(0)
    lc = defaultdict(list)
    for frac in (0.25, 0.5):
        for seed in range(3):
            sub = np.sort(rng.choice(len(train), int(frac * len(train)), replace=False))
            c, _ = decisions(protos["ours"], train.subset(sub))
            lc[frac].append(U.max(1) - U[i, c])
    lc[1.0] = [reg["ours"]]
    lcm = {f: np.mean(v, axis=0) for f, v in lc.items()}

    # output errors per model, from the raw labels of the test questions
    tid = set(map(str, test.ids))
    src_of = dict(zip(map(str, test.ids), test.source))
    err = defaultdict(Counter)        # (source, arm) -> Counter of causes
    tot = Counter()
    for f in sorted((ROOT / "runs" / "labels_more").glob("*.jsonl")):
        for r in read_jsonl(f):
            if r["prompt_id"] not in tid or r.get("score") is None:
                continue
            key = (src_of[r["prompt_id"]], r["arm"])
            tot[key] += 1
            c = output_error(r.get("text", ""), r.get("finish_reason"), graders[r["prompt_id"]], r.get("grade_details"), r["score"])
            if c:
                err[key][c] += 1
    chosen_fmt = {}
    for k in ("ours",):
        bad = np.zeros(n, bool)
        # format failure of the chosen answer for this question
        lab = {}
        for f in sorted((ROOT / "runs" / "labels_more").glob("*.jsonl")):
            if f.stem in arms:
                for r in read_jsonl(f):
                    if r["prompt_id"] in tid:
                        lab[(r["prompt_id"], r["arm"])] = r
        for j, pid in enumerate(map(str, test.ids)):
            r = lab.get((pid, arms[ch[k][j]]))
            if r is not None:
                c = output_error(r.get("text", ""), r.get("finish_reason"), graders[pid], r.get("grade_details"), r["score"])
                bad[j] = c is not None and (c.startswith("format") or c in ("cut off (token limit)", "empty", "repetition loop"))
        chosen_fmt[k] = bad

    def block(sel):
        s = np.flatnonzero(sel)
        cs = np.argmin(np.where(ok[s], L[s], np.inf), axis=1)
        has = ok[s].any(1)
        dist = np.bincount(cs[has], minlength=A) / max(1, has.sum())
        nz = dist[dist > 0]
        div = float(-(nz * np.log(nz)).sum() / np.log(A)) if len(nz) else 0.0
        c = ch["ours"][s]
        fail = ~ok[s, c]
        miss = fail & has
        cheaper = np.array([bool((ok[s[j]] & (L[s[j]] <= L[s[j], c[j]])).any()) for j in range(len(s))]) & fail
        solved = ok[s, c]
        fastest_ok = np.where(ok[s], L[s], np.inf).min(1)
        over = np.where(solved, L[s, c] - fastest_ok, 0.0)
        return {"n_test": int(len(s)),
                "q_ours": float(Q[s, c].mean()), "q_topic": float(Q[s, ch["topic"][s]].mean()),
                "q_best_model": float(Q[s].mean(0).max()), "best_model": arms[int(Q[s].mean(0).argmax())],
                "q_oracle": float(Q[s].max(1).mean()),
                "regret_ours": float(reg["ours"][s].mean()), "regret_topic": float(reg["topic"][s].mean()),
                "regret_diff_ci": boot_ci(reg["ours"][s] - reg["topic"][s]),
                "nobody": float(1 - has.mean()), "missed": float(miss.mean()), "missed_cheaper": float(cheaper.mean()),
                "overspend_s": float(over.mean()), "diversity": div,
                "cheapest_ok_share": {arms[k]: float(v) for k, v in enumerate(dist)},
                "chosen_share": {arms[k]: float(np.mean(c == k)) for k in range(A)},
                "calibration_gap": float(preds["ours"].q[s, c].mean() - Q[s, c].mean()),
                "chosen_format_fail": float(chosen_fmt["ours"][s].mean()),
                "regret_by_data": {f"{int(f * 100)}%": float(v[s].mean()) for f, v in lcm.items()},
                "data_slope": float(lcm[0.25][s].mean() - lcm[1.0][s].mean())}

    ntrain = Counter(train.source)
    res = {"n_train": len(train), "n_test": n, "lambda_per_s": lam, "total_regret_ours": float(reg["ours"].sum()),
           "overall": block(np.ones(n, bool)), "by_source": {}, "by_use_case": {}, "output_errors": {}}
    for src in sorted(set(test.source)):
        b = block(test.source == src)
        b["n_train"] = int(ntrain[src])
        b["use_case"] = str(test.use_case[test.source == src][0])
        b["regret_share"] = float(reg["ours"][test.source == src].sum() / reg["ours"].sum())
        if b["nobody"] >= 0.40:
            b["diagnosis"] = "pool-limited"
        elif b["chosen_format_fail"] >= 0.10:
            b["diagnosis"] = "format-limited"
        elif b["missed_cheaper"] >= 0.15 and b["data_slope"] > 0:
            b["diagnosis"] = "data-limited"
        else:
            b["diagnosis"] = "routed well"
        res["by_source"][src] = b
    for uc in sorted(set(test.use_case)):
        res["by_use_case"][uc] = block(test.use_case == uc)
    for (src, a), c in err.items():
        res["output_errors"].setdefault(src, {})[a] = {"n": tot[(src, a)], **{k: v / tot[(src, a)] for k, v in c.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "domains.json").write_text(json.dumps(res, indent=1))

    md = ["# Where routing loses, by dataset (fresh test)", "",
          f"Train {len(train)} questions, test {n} fresh questions; balanced mode; regret = best possible "
          f"(quality − {lam:.4f} × seconds) minus the router's, per question. See the docstring of "
          "scripts/domain_errors.py for every column.", "",
          "| dataset | use case | train n | test n | share of all regret | regret ours / topic | nobody solves | "
          "missed, a cheaper model solved | diversity | regret 25% → 100% data | chosen answer unparseable | diagnosis |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for src, b in sorted(res["by_source"].items(), key=lambda kv: -kv[1]["regret_share"]):
        md.append(f"| {src} | {b['use_case']} | {b['n_train']} | {b['n_test']} | {b['regret_share']:.0%} | "
                  f"{b['regret_ours']:.3f} / {b['regret_topic']:.3f} | {b['nobody']:.0%} | {b['missed_cheaper']:.0%} | "
                  f"{b['diversity']:.2f} | {b['regret_by_data']['25%']:.3f} → {b['regret_by_data']['100%']:.3f} | "
                  f"{b['chosen_format_fail']:.0%} | {b['diagnosis']} |")
    md += ["", "## Mechanical output errors by model (share of that model's answers on the dataset)", "",
           "Only failures with a mechanical cause: cut off, empty, repetition, unparseable format, wrong function. "
           "Wrong-but-well-formed answers are not counted.", ""]
    causes = sorted({c for d in res["output_errors"].values() for v in d.values() for c in v if c != "n"})
    allarms = sorted({a for d in res["output_errors"].values() for a in d})
    for cause in causes:
        rows = []
        for src, d in sorted(res["output_errors"].items()):
            vals = [d.get(a, {}).get(cause, 0.0) for a in allarms]
            if max(vals) >= 0.05:
                rows.append(f"| {src} | " + " | ".join(f"{v:.0%}" for v in vals) + " |")
        if rows:
            md += [f"**{cause}**", "", "| dataset | " + " | ".join(allarms) + " |", "|---|" + "---|" * len(allarms)] + rows + [""]
    (OUT / "domains.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
