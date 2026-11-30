"""Every difficulty model, judged the same way (data/external/difficulty/*.jsonl and data/external/nv_complexity.jsonl).

  python scripts/difficulty_models_eval.py   -> reports/difficulty_models/results.{json,md}

Per model, using its best numeric field (direction chosen on waves 1-2, then fixed):
  - correlation with the share of our five models that answered right: waves 1-2, the fresh test, the never-used datasets
  - AUROC for "Qwen3-0.6B answers right" (can it tell when the smallest model suffices?)
  - the item-response difficulty head fitted on the model's fields (+ our embedding): path AUC on the fresh test and
    the never-used datasets, against the shipped router family
  - its values on the probes ("create a list", "reverse a string", Manacher, "i love toast", ...)
Reference rows: our own embedding difficulty head and Qwen3-0.6B's mean log-probability.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace

import numpy as np
from sklearn.metrics import roc_auc_score

from llm_router.arms import load_pool
from llm_router.build import EMBEDDER
from llm_router.corpus import ARMS, Corpus, benchmark_records, concat
from llm_router.eval import curves as C
from llm_router.eval.ratios import default_tau
from llm_router.io_utils import read_jsonl, repo_path
from llm_router.routers.base import QualityRouter
from llm_router.routers.irt import DifficultyHead

OUT = repo_path("reports", "difficulty_models")


def load_scores() -> dict[str, dict[str, dict]]:
    skip = {x for x in os.environ.get("LLMR_DIFF_EXCLUDE", "").split(",") if x}   # stems evaluated elsewhere
    files = [f for f in sorted(repo_path("data", "external", "difficulty").glob("*.jsonl")) if f.stem not in skip]
    out = {f.stem: {r["id"]: r for r in read_jsonl(f)} for f in files}
    nv = repo_path("data", "external", "nv_complexity.jsonl")
    if nv.exists():
        out["nvidia-prompt-complexity"] = {r["id"]: r for r in read_jsonl(nv)}
    return out


def fields(scores: dict) -> list[str]:
    r = next(iter(scores.values()))
    return [k for k, v in r.items() if k != "id" and isinstance(v, (int, float)) and not isinstance(v, bool)]


def matrix(scores: dict, ids, keys) -> np.ndarray:
    M = np.array([[scores.get(str(i), {}).get(k, np.nan) for k in keys] for i in ids], float)
    col = np.nanmean(M, 0)
    return np.where(np.isfinite(M), M, np.where(np.isfinite(col), col, 0.0))


def share_solved(d, tau):
    Q = np.asarray(d.Q, float)
    return np.nanmean(np.where(np.isfinite(Q), Q >= np.asarray(tau)[:, None] - 1e-9, np.nan), axis=1)


def demean(x, groups):
    """x minus its group's mean (within-topic variation only)."""
    x = np.asarray(x, float)
    out = x.copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] = x[m] - np.nanmean(x[m])
    return out


def within_auroc(y, score, groups):
    """AUROC inside each group, averaged with group sizes as weights (groups with one class only are skipped)."""
    num = den = 0.0
    for g in np.unique(groups):
        m = groups == g
        if len(set(y[m])) == 2:
            num += m.sum() * roc_auc_score(y[m], score[m])
            den += m.sum()
    return float(num / den) if den else float("nan")


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 10 and np.std(x[ok]) > 0 else float("nan")


def main():
    pool = load_pool(arm_ids=ARMS)
    meta = json.loads(repo_path("artifacts", "router", "router.json").read_text())
    proto = QualityRouter.load(repo_path("artifacts", "router", "router.pkl"))
    proto = type(proto)(n_clusters=proto.n_clusters, smoothing=proto.smoothing)
    corpus = Corpus.load(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    rr = {**benchmark_records(), **{r["id"]: r for r in read_jsonl(repo_path("data", "reserve", "reserve_ood.jsonl"))}}
    tau = lambda d: default_tau([rr[str(i)]["grader"] for i in d.ids])
    train, test = corpus.holdout("fresh")
    test = test.subset(np.flatnonzero((test.emb @ train.emb.T).max(1) < 0.95))
    full12 = concat([corpus.waves["wave 1"], corpus.waves["wave 2"]])
    ood = Corpus.reserve_ood(pool, ARMS, (EMBEDDER["name"], EMBEDDER["backend"]))
    ood = ood.subset(np.flatnonzero((ood.emb @ full12.emb.T).max(1) < 0.95))
    sets = {"waves 1-2": full12, "fresh test": test, "never-used datasets": ood}
    s_idx = ARMS.index("qwen3-0.6b")
    solved = {k: share_solved(d, tau(d)) for k, d in sets.items()}
    small_right = {k: (np.nan_to_num(d.Q[:, s_idx]) >= np.asarray(tau(d)) - 1e-9) for k, d in sets.items()}

    def lat(d, pred):
        return np.column_stack([pool.profile_for_arm(a).latency(d.prompt_tokens, pred.tokens[:, k]) for k, a in enumerate(d.arm_ids)])

    routers = {"fresh test": proto.clone().fit(train), "never-used datasets": proto.clone().fit(full12)}
    base_auc = {}
    for k, trn in (("fresh test", train), ("never-used datasets", full12)):
        d = sets[k]
        p = routers[k].predict(d)
        lo, hi = C.latency_range(C.single_arm_policies(d.Q, d.L, d.arm_ids))
        base_auc[k] = (lo, hi, lat(d, p), float(C.path_area(*C.path_curve(C.sweep_tradeoff("r", p.q, lat(d, p), d.Q, d.L))[:2], lo, hi)))

    res = {"router_path_auc": {k: v[3] for k, v in base_auc.items()}, "models": {}}
    all_scores = load_scores()
    # reference rows, scored the same way: Qwen3-0.6B's own confidence (needs its answer first) and our embedding head
    ref_conf, ref_head = {}, {}
    head12 = DifficultyHead().fit(full12, tau(full12))
    for d in (full12, test, ood):
        if d.conf is not None:
            for i, v in zip(d.ids, d.conf[:, s_idx]):
                if np.isfinite(v):
                    ref_conf[str(i)] = {"id": str(i), "mean_logprob": float(v)}
        for i, v in zip(d.ids, head12.difficulty(d)):
            ref_head[str(i)] = {"id": str(i), "difficulty": float(v)}
    all_scores["(ours) qwen3-0.6b confidence"] = ref_conf
    all_scores["(ours) embedding difficulty head"] = ref_head
    cluster_of = {k: routers[k].km_ for k in routers}
    oof = {}
    for k, trn in (("fresh test", train), ("never-used datasets", full12)):
        half = np.arange(len(trn)) % 2
        q = np.zeros_like(np.asarray(trn.Q, float))
        for f in (0, 1):
            a_, b_ = np.flatnonzero(half != f), np.flatnonzero(half == f)
            q[b_] = proto.clone().fit(trn.subset(a_)).predict(trn.subset(b_)).q
        oof[k] = q
    from llm_router.eval.stats import stratified_bootstrap_weights
    for name, scores in all_scores.items():
        keys = fields(scores)
        if not keys:
            continue
        X12 = matrix(scores, full12.ids, keys)
        cs = [corr(X12[:, j], solved["waves 1-2"]) for j in range(len(keys))]
        j = int(np.nanargmax(np.abs(np.nan_to_num(cs))))
        sign = -1.0 if cs[j] > 0 else 1.0                 # oriented so that larger = harder
        best = keys[j]
        row = {"field": best, "coverage": float(np.mean([str(i) in scores for i in full12.ids]))}
        for k, d in sets.items():
            x = sign * matrix(scores, d.ids, [best])[:, 0]
            row[f"corr_{k}"] = corr(x, solved[k])
            ok = np.isfinite(x)
            row[f"auroc_small_right_{k}"] = float(roc_auc_score(small_right[k][ok], -x[ok])) if len(set(small_right[k][ok])) == 2 else float("nan")
        for k, trn in (("fresh test", train), ("never-used datasets", full12)):
            d = sets[k]
            lo, hi, L_, _ = base_auc[k]
            Ftr, Fte = matrix(scores, trn.ids, keys), matrix(scores, d.ids, keys)
            head = DifficultyHead().fit(replace(trn, emb=np.hstack([trn.emb, Ftr]).astype(np.float32)), tau(trn))
            pr = head.proba(replace(d, emb=np.hstack([d.emb, Fte]).astype(np.float32)))
            row[f"path_auc_head_{k}"] = float(C.path_area(*C.path_curve(C.sweep_tradeoff("h", pr, L_, d.Q, d.L))[:2], lo, hi))
        # within topic: the same, after removing each dataset's (and each router cluster's) average
        for k, d in sets.items():
            x = sign * matrix(scores, d.ids, [best])[:, 0]
            src = np.asarray(d.source)
            clu = cluster_of["never-used datasets" if k == "waves 1-2" else k].predict(d.emb)
            row[f"wcorr_source_{k}"] = corr(demean(x, src), demean(solved[k], src))
            row[f"wcorr_cluster_{k}"] = corr(demean(x, clu), demean(solved[k], clu))
            row[f"wauroc_small_right_{k}"] = within_auroc(small_right[k], -x, src)
        # routing: the router's cluster estimate plus a per-model shift for how much harder this question is than its
        # cluster's average; shifts fitted on cross-fitted training predictions; scored against the router alone
        for k, trn in (("fresh test", train), ("never-used datasets", full12)):
            d = sets[k]
            lo, hi, L_, auc_r = base_auc[k]
            km = cluster_of[k]
            ctr, cte = km.predict(trn.emb), km.predict(d.emb)
            xtr = sign * matrix(scores, trn.ids, [best])[:, 0]
            xte = sign * matrix(scores, d.ids, [best])[:, 0]
            means = {c: np.nanmean(xtr[ctr == c]) for c in np.unique(ctr)}
            gmean = float(np.nanmean(xtr))
            wtr = xtr - np.array([means.get(c, gmean) for c in ctr])
            wte = xte - np.array([means.get(c, gmean) for c in cte])
            sd = float(np.nanstd(wtr)) or 1.0
            wtr, wte = wtr / sd, wte / sd
            R = np.asarray(trn.Q, float) - oof[k]
            b = np.array([np.nansum(wtr * R[:, a]) / max(1e-9, np.sum(wtr[np.isfinite(R[:, a])] ** 2)) for a in range(R.shape[1])])
            qr = routers[k].predict(d).q
            qa = qr + wte[:, None] * b[None, :]
            ps_r = C.sweep_tradeoff("r", qr, L_, d.Q, d.L)
            ps_a = C.sweep_tradeoff("a", qa, L_, d.Q, d.L)
            W = stratified_bootstrap_weights(np.asarray(d.source if k != "fresh test" else d.use_case), B=500, seed=0)
            dd = np.array([C.path_area(*C.path_curve(ps_a, w)[:2], lo, hi) - C.path_area(*C.path_curve(ps_r, w)[:2], lo, hi) for w in W])
            gain = float(C.path_area(*C.path_curve(ps_a)[:2], lo, hi) - auc_r)
            row[f"router_plus_{k}"] = {"gain": gain, "ci": [float(np.quantile(dd, .025)), float(np.quantile(dd, .975))],
                                       "p": float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))),
                                       "slopes": {a: float(v) for a, v in zip(d.arm_ids, b)}}
        row["probes"] = {pid: scores.get(pid, {}).get(best) for pid in sorted(k for k in scores if k.startswith("probe:"))}
        res["models"][name] = row
        print(name, json.dumps({k: v for k, v in row.items() if k != "probes"}), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    order = sorted(res["models"].items(), key=lambda kv: -abs(np.nan_to_num(kv[1]["corr_fresh test"])))
    L = ["# Difficulty models from Hugging Face, judged on our models' real results", "",
         "Correlation: the model's score (oriented so larger = harder) vs the share of our five models that answered right; "
         "a perfect difficulty measure is strongly negative. AUROC: does it tell when Qwen3-0.6B is right (0.5 = no). "
         "Path AUC: the item-response difficulty head on the model's outputs plus our embedding, used as the quality "
         f"predictor (the shipped router family: fresh test {res['router_path_auc']['fresh test']:.4f}, never-used datasets "
         f"{res['router_path_auc']['never-used datasets']:.4f}).", "",
         "| model | field | corr waves 1-2 | corr fresh | corr never-used | AUROC 0.6B right (fresh) | path AUC fresh | path AUC never-used |",
         "|---|---|---|---|---|---|---|---|"]
    for name, r in order:
        L.append(f"| {name} | {r['field']} | {r['corr_waves 1-2']:+.2f} | {r['corr_fresh test']:+.2f} | {r['corr_never-used datasets']:+.2f} | "
                 f"{r['auroc_small_right_fresh test']:.3f} | {r['path_auc_head_fresh test']:.4f} | {r['path_auc_head_never-used datasets']:.4f} |")
    star = lambda p: "**" if p < 0.01 else "*" if p < 0.05 else ""
    L += ["", "## Within topic (what the router does not already know)", "",
          "Within-dataset and within-cluster correlation (each topic's average removed from both sides), within-dataset "
          "AUROC for when Qwen3-0.6B is right, and the router plus this model's within-cluster difficulty (path AUC gain vs "
          "the router alone, paired bootstrap; * p < 0.05, ** p < 0.01).", "",
          "| model | wcorr dataset (fresh) | wcorr cluster (fresh) | wcorr cluster (never-used) | within AUROC 0.6B (fresh) | router + difficulty, fresh | router + difficulty, never-used |",
          "|---|---|---|---|---|---|---|"]
    for name, r in sorted(res["models"].items(), key=lambda kv: np.nan_to_num(kv[1]["wcorr_cluster_fresh test"])):
        f, o = r["router_plus_fresh test"], r["router_plus_never-used datasets"]
        L.append(f"| {name} | {r['wcorr_source_fresh test']:+.2f} | {r['wcorr_cluster_fresh test']:+.2f} | "
                 f"{r['wcorr_cluster_never-used datasets']:+.2f} | {r['wauroc_small_right_fresh test']:.3f} | "
                 f"{f['gain']:+.4f}{star(f['p'])} [{f['ci'][0]:+.4f}, {f['ci'][1]:+.4f}] | "
                 f"{o['gain']:+.4f}{star(o['p'])} [{o['ci'][0]:+.4f}, {o['ci'][1]:+.4f}] |")
    probes = sorted({p for _, r in order for p in r["probes"]})
    L += ["", "Probe values (each model's own field and scale):", "", "| model | " + " | ".join(probes) + " |", "|---|" + "---|" * len(probes)]
    for name, r in order:
        L.append(f"| {name} | " + " | ".join("" if r["probes"].get(p) is None else f"{r['probes'][p]:.3g}" for p in probes) + " |")
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
