"""Does NVIDIA's prompt-complexity classifier measure difficulty for our models? (data/external/nv_complexity.jsonl)

  python scripts/complexity_eval.py   -> reports/complexity/results.{json,md}

1. Correlation of its scores with the share of our five models that answered each question right (waves 1-2, the
   fresh test and the seven never-used datasets), next to our own embedding difficulty head.
2. As a routing signal: the item-response difficulty head (routers/irt.py) fitted on (a) the classifier's outputs,
   (b) the router's embedding, (c) both; path AUC on the fresh test and the never-used datasets, and economy mode
   (cheapest model within a margin of the best) at the margins that keep >= 95% of balanced quality on validation.
3. Where the coding probes land.
"""
from __future__ import annotations

import json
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

NV = {r["id"]: r for r in read_jsonl(repo_path("data", "external", "nv_complexity.jsonl"))}
DIMS = ["creativity_scope", "reasoning", "contextual_knowledge", "number_of_few_shots", "domain_knowledge",
        "constraint_ct", "prompt_complexity_score", "task_type_prob"]
TASKS = sorted({r["task_type"] for r in NV.values()})
OUT = repo_path("reports", "complexity")


def nv_features(data) -> np.ndarray:
    rows = [NV.get(str(i)) for i in data.ids]
    num = np.array([[r[k] for k in DIMS] if r else [np.nan] * len(DIMS) for r in rows], float)
    onehot = np.array([[float(r is not None and r["task_type"] == t) for t in TASKS] for r in rows])
    return np.hstack([np.nan_to_num(num, nan=np.nanmean(num, 0)), onehot])


def with_features(data, kind: str):
    """RouterData whose `emb` is the feature set the difficulty head should use (hand features kept)."""
    if kind == "embedding":
        return data
    F = nv_features(data)
    if kind == "nv":
        return replace(data, emb=F.astype(np.float32))
    return replace(data, emb=np.hstack([data.emb, F]).astype(np.float32))


def share_solved(data, tau):
    Q = np.asarray(data.Q, float)
    return np.nanmean(np.where(np.isfinite(Q), Q >= np.asarray(tau)[:, None] - 1e-9, np.nan), axis=1)


def latency(pool, data, tokens):
    return np.column_stack([pool.profile_for_arm(a).latency(data.prompt_tokens, tokens[:, k]) for k, a in enumerate(data.arm_ids)])


def main():
    pool = load_pool(arm_ids=ARMS)
    meta = json.loads(repo_path("artifacts", "router", "router.json").read_text())
    lam = float(meta["modes"]["balanced"]["lam"])
    proto = QualityRouter.load(repo_path("artifacts", "router", "router.pkl"))
    proto = type(proto)(n_clusters=proto.n_clusters, smoothing=proto.smoothing)
    corpus = Corpus.load(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    recs = benchmark_records()
    ood_recs = {r["id"]: r for r in read_jsonl(repo_path("data", "reserve", "reserve_ood.jsonl"))}
    rr = {**recs, **ood_recs}
    tau = lambda d: default_tau([rr[str(i)]["grader"] for i in d.ids])
    res = {"coverage": float(np.mean([str(i) in NV for d in corpus.waves.values() for i in d.ids]))}

    train, test = corpus.holdout("fresh")
    ood = Corpus.reserve_ood(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    full12 = concat([corpus.waves["wave 1"], corpus.waves["wave 2"]])
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    tr, va = train.subset(np.flatnonzero(inner == "train")), train.subset(np.flatnonzero(inner == "val"))

    # 1. correlations with the share of models solving
    res["correlation"] = {}
    for name, d in (("waves 1-2", full12), ("fresh test", test), ("never-used datasets", ood)):
        s = share_solved(d, tau(d))
        ok = np.isfinite(s)
        nvs = nv_features(d)
        res["correlation"][name] = {k: float(np.corrcoef(nvs[ok, j], s[ok])[0, 1]) for j, k in enumerate(DIMS)}

    # 2. difficulty heads on each feature set
    res["heads"] = {}
    for kind in ("embedding", "nv", "both"):
        row = {}
        for name, trn, tst, val in (("fresh test", train, test, (tr, va)), ("never-used datasets", full12, ood, None)):
            tst = tst.subset(np.flatnonzero((tst.emb @ trn.emb.T).max(1) < 0.95))
            router = proto.clone().fit(trn)
            head = DifficultyHead().fit(with_features(trn, kind), tau(trn))
            pred = router.predict(tst)
            lat = latency(pool, tst, pred.tokens)
            p = head.proba(with_features(tst, kind))
            d = head.difficulty(with_features(tst, kind))
            s = share_solved(tst, tau(tst))
            ok = np.isfinite(s)
            lo, hi = C.latency_range(C.single_arm_policies(tst.Q, tst.L, tst.arm_ids))
            auc = lambda q: float(C.path_area(*C.path_curve(C.sweep_tradeoff("x", q, lat, tst.Q, tst.L))[:2], lo, hi))
            row[name] = {"corr_difficulty_share_solved": float(np.corrcoef(d[ok], s[ok])[0, 1]),
                         "path_auc_head": auc(p), "path_auc_router": auc(pred.q)}
            if name == "fresh test":       # economy at its validation margin vs balanced
                vtr, vva = val
                vr, vh = proto.clone().fit(vtr), DifficultyHead().fit(with_features(vtr, kind), tau(vtr))
                vp = vr.predict(vva)
                vl = latency(pool, vva, vp.tokens)
                mask = arm_mask(ModeConfig("x", "tradeoff"), vva.arm_ids, [False] * 5)
                ib = np.arange(len(vva))
                bq = np.nan_to_num(vva.Q[ib, decide(ModeConfig("b", "tradeoff", lam=lam), vp, vl, mask)]).mean()
                best = None
                for m in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
                    ch = decide(ModeConfig("e", "economy", margin=m), replace(vp, q=vh.proba(with_features(vva, kind))), vl, mask)
                    q, sec = np.nan_to_num(vva.Q[ib, ch]).mean(), vva.L[ib, ch].mean()
                    if q >= 0.95 * bq:
                        best = (m, q, sec)
                m = best[0] if best else 0.0
                it = np.arange(len(tst))
                ce = decide(ModeConfig("e", "economy", margin=m), replace(pred, q=p), lat, mask)
                cb = decide(ModeConfig("b", "tradeoff", lam=lam), pred, lat, mask)
                W = stratified_bootstrap_weights(tst.use_case, B=1000, seed=0)
                qe, le, qb, lb = np.nan_to_num(tst.Q[it, ce]), tst.L[it, ce], np.nan_to_num(tst.Q[it, cb]), tst.L[it, cb]
                dq = W @ (qe - qb) / W.sum(1)
                dl = W @ (le - lb) / W.sum(1)
                row["economy"] = {"margin": m, "quality": [float(qe.mean()), float(qb.mean())], "seconds": [float(le.mean()), float(lb.mean())],
                                  "d_quality_ci": [float(np.quantile(dq, .025)), float(np.quantile(dq, .975))],
                                  "d_seconds_ci": [float(np.quantile(dl, .025)), float(np.quantile(dl, .975))]}
        res["heads"][kind] = row
        print(kind, json.dumps(row)[:400], flush=True)

    # 3. the probes, with the head on both feature sets (trained on waves 1-2)
    probes = {k: v for k, v in NV.items() if k.startswith("probe:")}
    res["probes"] = {k: {"complexity": v["prompt_complexity_score"], "reasoning": v["reasoning"], "constraints": v["constraint_ct"],
                         "task": v["task_type"]} for k, v in sorted(probes.items())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    L = ["# NVIDIA prompt-complexity classifier as a difficulty signal", "",
         "Correlation with the share of our five models that answered right (negative = higher score, fewer solve):", "",
         "| data | " + " | ".join(DIMS) + " |", "|---|" + "---|" * len(DIMS)]
    for name, c in res["correlation"].items():
        L.append(f"| {name} | " + " | ".join(f"{c[k]:+.2f}" for k in DIMS) + " |")
    L += ["", "Difficulty head (item-response) on each feature set:", "",
          "| features | data | corr(difficulty, share solved) | path AUC: head | path AUC: router |", "|---|---|---|---|---|"]
    for kind, row in res["heads"].items():
        for name in ("fresh test", "never-used datasets"):
            r = row[name]
            L.append(f"| {kind} | {name} | {r['corr_difficulty_share_solved']:+.2f} | {r['path_auc_head']:.4f} | {r['path_auc_router']:.4f} |")
    L += ["", "Economy mode on the fresh test (margin from the 95%-of-balanced requirement on validation):", "",
          "| features | margin | economy quality / s | balanced quality / s | Δ quality 95% CI | Δ seconds 95% CI |", "|---|---|---|---|---|---|"]
    for kind, row in res["heads"].items():
        e = row["economy"]
        L.append(f"| {kind} | {e['margin']} | {e['quality'][0]:.3f} / {e['seconds'][0]:.1f} | {e['quality'][1]:.3f} / {e['seconds'][1]:.1f} | "
                 f"[{e['d_quality_ci'][0]:+.3f}, {e['d_quality_ci'][1]:+.3f}] | [{e['d_seconds_ci'][0]:+.1f}, {e['d_seconds_ci'][1]:+.1f}] |")
    L += ["", "Probes (classifier outputs):", "", "| probe | task | complexity | reasoning | constraints |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['task']} | {v['complexity']:.3f} | {v['reasoning']:.3f} | {v['constraints']:.3f} |" for k, v in res["probes"].items()]
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
