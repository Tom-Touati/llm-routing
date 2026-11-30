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
    files = sorted(repo_path("data", "external", "difficulty").glob("*.jsonl"))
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
    probes = sorted({p for _, r in order for p in r["probes"]})
    L += ["", "Probe values (each model's own field and scale):", "", "| model | " + " | ".join(probes) + " |", "|---|" + "---|" * len(probes)]
    for name, r in order:
        L.append(f"| {name} | " + " | ".join("" if r["probes"].get(p) is None else f"{r['probes'][p]:.3g}" for p in probes) + " |")
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
