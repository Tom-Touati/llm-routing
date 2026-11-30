"""Speculative cascade: the smallest model answers first; its own confidence tells how hard the question is. If its
answer looks good enough it is shown, otherwise the stronger model's answer is (in production started in parallel and
cancelled when the small answer is accepted).

  python scripts/speculative.py [--B 2000]   -> reports/speculative/results.{json,md}

Signals from the small model's answer (all in the labels: mean token log-probability, answer length) plus the
router's prediction for it. An acceptor (logistic regression) predicts "the small model's answer is right" from them;
accepting when P >= t, the threshold t traces a quality-latency curve. Latency accounting:
  parallel     accepted -> small model's time; rejected -> the stronger model's time (it started at t = 0)
  sequential   accepted -> small model's time; rejected -> small + stronger (one CPU, as on a laptop)
The stronger model is the shipped router's balanced choice. Trained on wave 1 + second-wave train; tested on the fresh
test and on the seven never-used datasets (trained on waves 1-2).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from llm_router.arms import load_pool
from llm_router.build import EMBEDDER
from llm_router.corpus import ARMS, Corpus, benchmark_records, concat
from llm_router.eval import curves as C
from llm_router.eval.ratios import default_tau
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.io_utils import read_jsonl, repo_path
from llm_router.policy import ModeConfig, arm_mask, decide
from llm_router.routers.base import QualityRouter

SMALL = "qwen3-0.6b"
OUT = repo_path("reports", "speculative")
star = lambda p: "**" if p < 0.01 else "*" if p < 0.05 else ""


def p_two_sided(d):
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def latency(pool, data, tokens):
    return np.column_stack([pool.profile_for_arm(a).latency(data.prompt_tokens, tokens[:, k]) for k, a in enumerate(data.arm_ids)])


def features(data, router_q, s):
    conf = np.asarray(data.conf[:, s], float) if data.conf is not None else np.zeros(len(data))
    conf = np.where(np.isfinite(conf), conf, np.nanmedian(conf))
    T = np.log1p(np.where(np.isfinite(data.T[:, s]), data.T[:, s], 0.0))
    return np.column_stack([conf, T, router_q[:, s], router_q.max(1), np.log1p(data.prompt_tokens)])


def curve(accept_p, small_q, small_l, heavy_q, heavy_l, mode: str):
    """Quality and seconds per question for each threshold (rows), parallel or sequential latency."""
    ts = np.r_[np.quantile(accept_p, np.linspace(0, 1, 41)), 1.01]
    Qs, Ls = [], []
    for t in ts:
        acc = accept_p >= t
        Qs.append(np.where(acc, small_q, heavy_q))
        Ls.append(np.where(acc, small_l, heavy_l if mode == "parallel" else small_l + heavy_l))
    return C.PolicySet(mode, np.array(Qs), np.array(Ls), [f"t={t:.3f}" for t in ts])


def evaluate(name, train, test, pool, lam, proto, tau_of, B):
    s = list(test.arm_ids).index(SMALL)
    router = proto.clone().fit(train)
    # acceptor trained on the training data with out-of-sample router predictions (two folds)
    half = np.arange(len(train)) % 2
    Xtr, ytr = [], []
    for f in (0, 1):
        a, b = train.subset(np.flatnonzero(half != f)), train.subset(np.flatnonzero(half == f))
        rq = proto.clone().fit(a).predict(b).q
        Xtr.append(features(b, rq, s))
        ytr.append(np.nan_to_num(b.Q[:, s]) >= np.asarray(tau_of(b)) - 1e-9)
    acc_model = LogisticRegression(C=1.0, max_iter=2000).fit(np.vstack(Xtr), np.concatenate(ytr))
    pred = router.predict(test)
    lat = latency(pool, test, pred.tokens)
    mask = arm_mask(ModeConfig("x", "tradeoff"), test.arm_ids, [False] * len(test.arm_ids))
    heavy = np.asarray(decide(ModeConfig("b", "tradeoff", lam=lam), pred, lat, mask), int)
    i = np.arange(len(test))
    Qz = np.nan_to_num(test.Q)
    small_q, small_l, heavy_q, heavy_l = Qz[:, s], test.L[:, s], Qz[i, heavy], test.L[i, heavy]
    X = features(test, pred.q, s)
    p_acc = acc_model.predict_proba(X)[:, 1]
    right = Qz[:, s] >= np.asarray(tau_of(test)) - 1e-9
    solved = np.nanmean(np.where(np.isfinite(test.Q), test.Q >= np.asarray(tau_of(test))[:, None] - 1e-9, np.nan), 1)
    from sklearn.metrics import roc_auc_score

    out = {"n": int(len(test)),
           "small_right_share": float(right.mean()),
           "auroc_small_right": {"acceptor": float(roc_auc_score(right, p_acc)),
                                 "mean_logprob_alone": float(roc_auc_score(right, X[:, 0])),
                                 "router_prediction_alone": float(roc_auc_score(right, pred.q[:, s]))},
           "corr_confidence_share_solved": float(np.corrcoef(X[:, 0][np.isfinite(solved)], solved[np.isfinite(solved)])[0, 1])}
    lo, hi = C.latency_range(C.single_arm_policies(test.Q, test.L, test.arm_ids))
    W = stratified_bootstrap_weights(np.asarray(test.use_case), B=B, seed=0)
    pss = {"speculative (parallel)": curve(p_acc, small_q, small_l, heavy_q, heavy_l, "parallel"),
           "cascade (sequential)": curve(p_acc, small_q, small_l, heavy_q, heavy_l, "sequential"),
           "router": C.sweep_tradeoff("router", pred.q, lat, test.Q, test.L)}
    auc = {k: float(C.path_area(*C.path_curve(ps)[:2], lo, hi)) for k, ps in pss.items()}
    boot = {k: np.array([C.path_area(*C.path_curve(ps, w)[:2], lo, hi) for w in W]) for k, ps in pss.items()}
    out["path_auc"] = auc
    for k in ("speculative (parallel)", "cascade (sequential)"):
        d = boot[k] - boot["router"]
        out[f"{k} vs router"] = {"gain": auc[k] - auc["router"], "ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                                 "p": p_two_sided(d)}
    # the operating point that keeps the router's balanced quality: how much time does the parallel version save?
    bq, bl = heavy_q.mean(), heavy_l.mean()
    ps = pss["speculative (parallel)"]
    ml, mq = ps.means()                      # PolicySet.means() -> (seconds, quality)
    ok = np.flatnonzero(mq >= bq - 1e-9)
    k = ok[np.argmin(ml[ok])] if len(ok) else int(np.argmax(mq))
    acc_share = float((p_acc >= float(ps.labels[k].split("=")[1])).mean())
    out["at_balanced_quality"] = {"balanced": {"quality": float(bq), "seconds": float(bl)},
                                  "speculative": {"quality": float(mq[k]), "seconds": float(ml[k]), "accepted_small": acc_share,
                                                  "wasted_heavy_seconds_per_question": float(acc_share * np.mean(np.minimum(small_l, heavy_l)))}}
    # fair comparison at matched speed: at each speculative operating point, the router's quality at the same seconds
    rx, ry, _ = C.path_curve(pss["router"])
    matched = []
    for frac in (0.25, 0.5, 0.75):
        t = float(np.quantile(p_acc, frac))
        acc = p_acc >= t
        sq, sl = np.where(acc, small_q, heavy_q), np.where(acc, small_l, heavy_l)
        d = []
        for w in W[:500]:
            wx, wy, _ = C.path_curve(pss["router"], w)
            d.append((w @ sq) / w.sum() - float(np.interp((w @ sl) / w.sum(), wx, wy)))
        d = np.array(d)
        matched.append({"accept_share": float(acc.mean()), "seconds": float(sl.mean()), "quality": float(sq.mean()),
                        "router_quality_same_seconds": float(np.interp(sl.mean(), rx, ry)),
                        "gain": float(sq.mean() - np.interp(sl.mean(), rx, ry)),
                        "ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))], "p": p_two_sided(d)})
    out["matched_speed"] = matched
    print(name, json.dumps(out)[:600], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    pool = load_pool(arm_ids=ARMS)
    meta = json.loads(repo_path("artifacts", "router", "router.json").read_text())
    lam = float(meta["modes"]["balanced"]["lam"])
    proto = QualityRouter.load(repo_path("artifacts", "router", "router.pkl"))
    proto = type(proto)(n_clusters=proto.n_clusters, smoothing=proto.smoothing)
    corpus = Corpus.load(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    rr = {**benchmark_records(), **{r["id"]: r for r in read_jsonl(repo_path("data", "reserve", "reserve_ood.jsonl"))}}
    tau_of = lambda d: default_tau([rr[str(i)]["grader"] for i in d.ids])
    train, test = corpus.holdout("fresh")
    test = test.subset(np.flatnonzero((test.emb @ train.emb.T).max(1) < 0.95))
    full12 = concat([corpus.waves["wave 1"], corpus.waves["wave 2"]])
    ood = Corpus.reserve_ood(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    ood = ood.subset(np.flatnonzero((ood.emb @ full12.emb.T).max(1) < 0.95))
    res = {"fresh test": evaluate("fresh test", train, test, pool, lam, proto, tau_of, a.B),
           "never-used datasets": evaluate("never-used datasets", full12, ood, pool, lam, proto, tau_of, a.B)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    L = ["# Speculative cascade: the smallest model's own confidence as the difficulty signal", "",
         "Qwen3-0.6B answers first; an acceptor (its mean token log-probability, answer length and the router's prediction) "
         "decides whether to show its answer or the router's balanced choice. Path AUC over acceptance thresholds; paired "
         "bootstrap by use case or dataset; * p < 0.05, ** p < 0.01.", ""]
    for name, r in res.items():
        b, sp = r["at_balanced_quality"]["balanced"], r["at_balanced_quality"]["speculative"]
        L += [f"## {name} ({r['n']:,} held-out questions)", "",
              f"- Qwen3-0.6B is right on {r['small_right_share']:.0%} of them",
              f"- telling when it is right (AUROC): acceptor {r['auroc_small_right']['acceptor']:.3f}, its log-probability alone "
              f"{r['auroc_small_right']['mean_logprob_alone']:.3f}, the router's prediction alone {r['auroc_small_right']['router_prediction_alone']:.3f}",
              f"- its confidence vs the share of models solving the question: correlation {r['corr_confidence_share_solved']:+.2f}",
              f"- path AUC: router {r['path_auc']['router']:.4f}, speculative (parallel) {r['path_auc']['speculative (parallel)']:.4f}, "
              f"cascade (sequential) {r['path_auc']['cascade (sequential)']:.4f}"]
        for k in ("speculative (parallel)", "cascade (sequential)"):
            g = r[f"{k} vs router"]
            L.append(f"- {k} vs router: {g['gain']:+.4f}{star(g['p'])} [{g['ci'][0]:+.4f}, {g['ci'][1]:+.4f}]")
        L += ["", "| small answer accepted | quality | seconds | router at the same seconds | difference |", "|---|---|---|---|---|"]
        L += [f"| {m['accept_share']:.0%} | {m['quality']:.3f} | {m['seconds']:.1f} | {m['router_quality_same_seconds']:.3f} | "
              f"{m['gain']:+.3f}{star(m['p'])} [{m['ci'][0]:+.3f}, {m['ci'][1]:+.3f}] |" for m in r["matched_speed"]]
        L += ["", f"- at balanced mode's quality ({b['quality']:.3f} at {b['seconds']:.1f} s): speculative {sp['quality']:.3f} at "
              f"{sp['seconds']:.1f} s, accepting the small answer on {sp['accepted_small']:.0%}, about "
              f"{sp['wasted_heavy_seconds_per_question']:.1f} s of cancelled heavy work per question", ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
