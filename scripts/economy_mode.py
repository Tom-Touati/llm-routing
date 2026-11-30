"""Economy mode: the cheapest model whose chance of being right (from the difficulty head) is within a margin of the
best model's. The margin comes from a stated requirement, set on validation data and checked on held-out data:

    keep at least 95% of balanced mode's quality, at the lowest time

  python scripts/economy_mode.py [--B 2000] [--ship]   -> reports/economy/results.{json,md}
                                                          (--ship: artifacts/router/difficulty_head.pkl + router.json)

Training data: waves 1-2 (the third wave's raw labels were lost with the GPU box that held them). Held-out tests:
the second-wave fresh test (trained on wave 1 + second-wave train) and the seven never-used datasets (trained on
waves 1-2). Balanced mode is the shipped router family at the shipped balanced rate; times use the reference profile.
"""
from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import replace

import numpy as np

from llm_router.arms import load_pool
from llm_router.build import EMBEDDER
from llm_router.corpus import ARMS, Corpus, benchmark_records, concat
from llm_router.eval import curves as C
from llm_router.eval.ratios import default_tau
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.io_utils import read_jsonl, repo_path
from llm_router.policy import ModeConfig, arm_mask, decide
from llm_router.routers.base import QualityRouter
from llm_router.routers.irt import DifficultyHead
from llm_router.splits import split_assign

REQUIREMENT = 0.95                       # economy keeps >= 95% of balanced mode's quality on validation
MARGINS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
ART = repo_path("artifacts", "router")
OUT = repo_path("reports", "economy")
star = lambda p: "**" if p < 0.01 else "*" if p < 0.05 else ""


def p_two_sided(d):
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def taus(data, recs):
    return default_tau([recs[str(i)]["grader"] for i in data.ids])


class Setup:
    """Router (shipped family and settings) and difficulty head trained on `train`, decisions on `test`."""

    def __init__(self, train, pool, router_proto: QualityRouter, lam: float, recs):
        self.pool, self.lam = pool, lam
        self.router = router_proto.clone().fit(train)
        self.head = DifficultyHead().fit(train, taus(train, recs))

    def choices(self, test, margin: float | None = None, kind: str = "balanced"):
        pred = self.router.predict(test)
        lat = np.column_stack([self.pool.profile_for_arm(a).latency(test.prompt_tokens, pred.tokens[:, k])
                               for k, a in enumerate(test.arm_ids)])
        mask = arm_mask(ModeConfig("x", "tradeoff"), test.arm_ids, [self.pool.arm(a).deep_capable for a in test.arm_ids])
        if kind == "balanced":
            return np.asarray(decide(ModeConfig("balanced", "tradeoff", lam=self.lam), pred, lat, mask), int)
        if kind == "fast_cheapest":
            return np.argmin(np.where(mask[None, :], lat, np.inf), axis=1)
        return np.asarray(decide(ModeConfig("economy", "economy", margin=margin), replace(pred, q=self.head.proba(test)),
                                 lat, mask), int)


def outcome(data, ch):
    i = np.arange(len(data))
    return np.nan_to_num(data.Q[i, ch]), data.L[i, ch]


def compare(data, a, b, W):
    qa, la = outcome(data, a)
    qb, lb = outcome(data, b)
    dq, dl = W @ (qa - qb) / W.sum(1), W @ (la - lb) / W.sum(1)
    return {"quality": [float(qa.mean()), float(qb.mean())], "seconds": [float(la.mean()), float(lb.mean())],
            "d_quality": float(qa.mean() - qb.mean()), "d_quality_ci": [float(np.quantile(dq, .025)), float(np.quantile(dq, .975))],
            "d_quality_p": p_two_sided(dq), "d_seconds": float(la.mean() - lb.mean()),
            "d_seconds_ci": [float(np.quantile(dl, .025)), float(np.quantile(dl, .975))], "d_seconds_p": p_two_sided(dl),
            "quality_share": float(qa.mean() / max(qb.mean(), 1e-9))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--ship", action="store_true")
    a = ap.parse_args()
    pool = load_pool(arm_ids=ARMS)
    meta = json.loads((ART / "router.json").read_text())
    lam = float(meta["modes"]["balanced"]["lam"])
    proto = QualityRouter.load(ART / "router.pkl")
    proto = type(proto)(n_clusters=proto.n_clusters, smoothing=proto.smoothing)     # same family and settings, unfitted
    corpus = Corpus.load(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    recs = benchmark_records()
    res = {"requirement": f"economy keeps >= {REQUIREMENT:.0%} of balanced mode's quality on validation", "balanced_lam": lam}

    # 1. margin from the requirement, on an inner validation split of the fresh test's training data
    train, test = corpus.holdout("fresh")
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    tr, va = train.subset(np.flatnonzero(inner == "train")), train.subset(np.flatnonzero(inner == "val"))
    s_va = Setup(tr, pool, proto, lam, recs)
    qb_va, lb_va = outcome(va, s_va.choices(va))
    grid = []
    for m in MARGINS:
        q, l = outcome(va, s_va.choices(va, m, "economy"))
        grid.append({"margin": m, "quality": float(q.mean()), "seconds": float(l.mean()), "share": float(q.mean() / qb_va.mean())})
    ok = [g for g in grid if g["share"] >= REQUIREMENT]
    margin = max(ok, key=lambda g: g["margin"])["margin"] if ok else 0.0
    res.update(validation={"balanced": {"quality": float(qb_va.mean()), "seconds": float(lb_va.mean())}, "grid": grid},
               margin=margin)
    print(f"margin {margin} (validation: balanced {qb_va.mean():.3f} at {lb_va.mean():.1f}s)", flush=True)

    # 2. held-out: the fresh test (trained on wave 1 + second-wave train) and the never-used datasets (waves 1-2)
    ood = Corpus.reserve_ood(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    ood_recs = {r["id"]: r for r in read_jsonl(repo_path("data", "reserve", "reserve_ood.jsonl"))}
    full12 = concat([corpus.waves["wave 1"], corpus.waves["wave 2"]])
    for name, trn, tst, strata, rr in (("fresh test", train, test, "use_case", recs),
                                       ("never-used datasets", full12, ood, "source", {**recs, **ood_recs})):
        tst = tst.subset(np.flatnonzero((tst.emb @ trn.emb.T).max(1) < 0.95))
        st = Setup(trn, pool, proto, lam, rr)
        W = stratified_bootstrap_weights(np.asarray(getattr(tst, strata)), B=a.B, seed=0)
        eco, bal = st.choices(tst, margin, "economy"), st.choices(tst)
        cheap = st.choices(tst, kind="fast_cheapest")
        d10 = st.head.score10(tst)
        solved = np.nanmean(np.where(np.isfinite(tst.Q), tst.Q >= np.asarray(taus(tst, rr))[:, None] - 1e-9, np.nan), axis=1)
        # path AUC of the difficulty head used as the quality predictor, against the router's own
        lat = np.column_stack([pool.profile_for_arm(x).latency(tst.prompt_tokens, st.router.predict(tst).tokens[:, k])
                               for k, x in enumerate(tst.arm_ids)])
        lo, hi = C.latency_range(C.single_arm_policies(tst.Q, tst.L, tst.arm_ids))
        auc = lambda q: float(C.path_area(*C.path_curve(C.sweep_tradeoff("x", q, lat, tst.Q, tst.L))[:2], lo, hi))
        res[name] = {"n": int(len(tst)),
                     "economy_vs_balanced": compare(tst, eco, bal, W),
                     "economy_vs_cheapest": compare(tst, eco, cheap, W),
                     "usage_economy": {x: float((eco == k).mean()) for k, x in enumerate(tst.arm_ids)},
                     "usage_balanced": {x: float((bal == k).mean()) for k, x in enumerate(tst.arm_ids)},
                     "difficulty_vs_share_solved_corr": float(np.corrcoef(d10[np.isfinite(solved)], solved[np.isfinite(solved)])[0, 1]),
                     "path_auc": {"router": auc(st.router.predict(tst).q), "difficulty head": auc(st.head.proba(tst))}}
        e = res[name]["economy_vs_balanced"]
        print(f"{name}: economy {e['quality'][0]:.3f} at {e['seconds'][0]:.1f}s vs balanced {e['quality'][1]:.3f} at "
              f"{e['seconds'][1]:.1f}s; corr(difficulty, share solved) {res[name]['difficulty_vs_share_solved_corr']:+.2f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    fmt = lambda e: (f"quality {e['quality'][0]:.3f} vs {e['quality'][1]:.3f} ({e['d_quality']:+.3f}{star(e['d_quality_p'])} "
                     f"[{e['d_quality_ci'][0]:+.3f}, {e['d_quality_ci'][1]:+.3f}], {e['quality_share']:.0%}), seconds "
                     f"{e['seconds'][0]:.1f} vs {e['seconds'][1]:.1f} ({e['d_seconds']:+.1f}{star(e['d_seconds_p'])} "
                     f"[{e['d_seconds_ci'][0]:+.1f}, {e['d_seconds_ci'][1]:+.1f}])")
    L = ["# Economy mode: the difficulty head", "",
         "P(model answers right) = sigmoid(slope x (ability - difficulty(question))), difficulty predicted from the question's "
         "embedding and simple features (src/llm_router/routers/irt.py). Economy picks the cheapest model whose chance is within "
         f"a margin of the best. Requirement: {res['requirement']}; margin {margin} (validation grid below). "
         "Paired bootstrap; * p < 0.05, ** p < 0.01. Trained on waves 1-2.", ""]
    for name in ("fresh test", "never-used datasets"):
        r = res[name]
        L += [f"## {name} ({r['n']:,} held-out questions)", "",
              f"- economy vs balanced: {fmt(r['economy_vs_balanced'])}",
              f"- economy vs always the fastest model: {fmt(r['economy_vs_cheapest'])}",
              f"- difficulty (0-10) vs the share of models that solved the question: correlation {r['difficulty_vs_share_solved_corr']:+.2f}",
              f"- path AUC with the difficulty head as the quality predictor {r['path_auc']['difficulty head']:.4f} vs the router's "
              f"{r['path_auc']['router']:.4f}",
              "- model usage, economy: " + ", ".join(f"{k} {v:.0%}" for k, v in r["usage_economy"].items()),
              "- model usage, balanced: " + ", ".join(f"{k} {v:.0%}" for k, v in r["usage_balanced"].items()), ""]
    L += ["## Validation grid", "", "| margin | quality | seconds | share of balanced quality |", "|---|---|---|---|"]
    L += [f"| {g['margin']} | {g['quality']:.3f} | {g['seconds']:.1f} | {g['share']:.0%} |" for g in grid]
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    if a.ship:      # the shipped head: all of waves 1-2
        head = DifficultyHead().fit(full12, taus(full12, recs))
        with open(ART / "difficulty_head.pkl", "wb") as fh:
            pickle.dump(head, fh)
        meta["modes"]["economy"] = ModeConfig("economy", "economy", margin=margin, notes=(
            f"cheapest model within {margin} of the best chance of being right (difficulty head, waves 1-2); "
            f"margin from: {res['requirement']}")).to_dict()
        order = ["fast", "economy", "balanced", "accurate", "deep"]
        meta["modes"] = {k: meta["modes"][k] for k in order if k in meta["modes"]}
        (ART / "router.json").write_text(json.dumps(meta, indent=2))
        cj = ART / "consequence.json"
        if cj.exists():
            c = json.loads(cj.read_text())
            c.setdefault("policy", {})["applies_to"] = sorted(set(c["policy"].get("applies_to", ["fast", "balanced"])) | {"economy"})
            cj.write_text(json.dumps(c, indent=2))
        print(f"shipped: difficulty_head.pkl (n={len(full12)}), economy margin {margin}")


if __name__ == "__main__":
    main()
