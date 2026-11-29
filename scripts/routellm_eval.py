"""RouteLLM on its home ground (gap 6): weak qwen3-0.6b vs strong qwen3-4b, development 5-fold CV (cv_lab folds).

Routers, each giving a score per prompt (higher = send to the strong model); the threshold is swept so that a share c
of prompts goes to the strong model:
  random                       expected PGR = c (APGR 0.5)
  routellm_bert_released       the released RouteLLM BERT checkpoint (GPT-4 vs Mixtral), zero-shot
  routellm_sw / routellm_mf    the RouteLLM recipe retrained on our labels (routers/routellm_local.py)
  routellm_bert_retrained      if runs/routellm/bert_oof.npz exists (scripts/routellm_bert.py, GPU)
  ours: topic_trained, fine_topic, fine_resid_knn restricted to the two models; score = q_strong - q_weak
Metrics (RouteLLM eqs. 4-8): PGR(c), APGR = mean PGR over c in [0,1] (101 points), CPT(50%), CPT(80%); paired
bootstrap CI (prompts resampled within use case) of each APGR minus topic_trained's.
  python scripts/routellm_eval.py  -> reports/standard/routellm.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import cv_lab  # noqa: E402
from llm_router.eval.experiment import default_specs, tune_family  # noqa: E402
from llm_router.routers.external import load_scores  # noqa: E402
from llm_router.routers.residual import residual_specs  # noqa: E402
from llm_router.routers.routellm_local import MFRouteLLM, SWRankingRouter, strong_wins  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402

WEAK, STRONG = "qwen3-0.6b", "qwen3-4b"
GRID = np.linspace(0, 1, 101)


def pgr_curve(score, qw, qs, idx=None):
    if idx is not None:
        score, qw, qs = score[idx], qw[idx], qs[idx]
    n = len(score)
    order = np.argsort(-score, kind="stable")
    gain = np.r_[0.0, np.cumsum((qs - qw)[order])]          # sending the top-k scores to strong
    base, full = qw.sum(), qs.sum()
    ks = np.round(GRID * n).astype(int)
    q = base + gain[ks]
    return (q - base) / max(full - base, 1e-9)


def summarise(curve):
    out = {"APGR": float(curve.mean())}
    for x in (0.5, 0.8):
        hit = np.flatnonzero(curve >= x)
        out[f"CPT({int(x * 100)}%)"] = float(GRID[hit[0]]) if len(hit) else float("nan")
    return out


def main():
    pool, data = cv_lab.load("auto_only")
    d2 = data.select_arms([WEAK, STRONG])
    groups = cv_lab.dup_groups(data.emb_q)
    folds = cv_lab.make_folds(data.ids, np.array([f"{u}|{s}" for u, s in zip(data.use_case, data.source)]), groups, 5)
    qw, qs = np.nan_to_num(d2.Q[:, 0]), np.nan_to_num(d2.Q[:, 1])
    scores = {k: np.zeros(len(d2)) for k in ("routellm_sw", "routellm_sw_g1e2", "routellm_sw_g1e4", "routellm_mf", "topic_trained", "fine_topic", "fine_resid_knn")}
    specs = {s.family: s for s in default_specs(None, fast=True) + residual_specs()}
    for f in range(5):
        tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        dtr, dte = d2.subset(tr), d2.subset(te)
        scores["routellm_sw"][te] = SWRankingRouter(WEAK, STRONG).fit(dtr).score(dte)
        # fairness: sharper similarity weighting than the paper's gamma = 10 (reported as development variants)
        scores["routellm_sw_g1e2"][te] = SWRankingRouter(WEAK, STRONG, gamma=1e2).fit(dtr).score(dte)
        scores["routellm_sw_g1e4"][te] = SWRankingRouter(WEAK, STRONG, gamma=1e4).fit(dtr).score(dte)
        scores["routellm_mf"][te] = MFRouteLLM(WEAK, STRONG).fit(dtr).score(dte)
        inner = split_assign(dtr.ids, dtr.use_case, seed=14 + f, frac=(0.82, 0.18, 0.0))
        itr, iva = dtr.subset(np.flatnonzero(inner == "train")), dtr.subset(np.flatnonzero(inner == "val"))
        for fam in ("topic_trained", "fine_topic", "fine_resid_knn"):
            r = tune_family(specs[fam], itr, iva, pool).router.fit(dtr)
            q = r.predict(dte).q
            scores[fam][te] = q[:, 1] - q[:, 0]
        print("fold", f, flush=True)
    ext = load_scores(ROOT / "data" / "external" / "routellm_bert.jsonl", "score")
    if ext:
        scores["routellm_bert_released"] = np.array([ext.get(str(i), np.nan) for i in d2.ids], dtype=float)
        scores["routellm_bert_released"] = np.where(np.isfinite(scores["routellm_bert_released"]), scores["routellm_bert_released"],
                                                    np.nanmedian(scores["routellm_bert_released"]))
    bert = ROOT / "runs" / "routellm" / "bert_oof.npz"
    if bert.exists():
        z = np.load(bert, allow_pickle=False)
        m = dict(zip(z["ids"].tolist(), z["score"]))
        scores["routellm_bert_retrained"] = np.array([m.get(str(i), 0.5) for i in d2.ids])
    res = {"weak": WEAK, "strong": STRONG, "n": len(d2), "q_weak": float(qw.mean()), "q_strong": float(qs.mean()),
           "share_strong_needed": float((strong_wins(d2.Q, 0, 1) == 1).mean()),
           "random": {"APGR": 0.5, "CPT(50%)": 0.5, "CPT(80%)": 0.8}}
    curves = {k: pgr_curve(s, qw, qs) for k, s in scores.items()}
    rng = np.random.default_rng(0)
    uc = np.asarray(d2.use_case)
    gs = [np.flatnonzero(uc == u) for u in np.unique(uc)]
    boots = [np.concatenate([g[rng.integers(0, len(g), len(g))] for g in gs]) for _ in range(500)]
    ref = np.array([pgr_curve(scores["topic_trained"], qw, qs, b).mean() for b in boots])
    for k, c in curves.items():
        res[k] = summarise(c)
        d = np.array([pgr_curve(scores[k], qw, qs, b).mean() for b in boots]) - ref
        res[k]["APGR_minus_topic_ci"] = [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
        res[k]["curve"] = c[::10].round(3).tolist()
    out = ROOT / "reports" / "standard"
    out.mkdir(parents=True, exist_ok=True)
    (out / "routellm.json").write_text(json.dumps(res, indent=1))
    L = [f"# RouteLLM on its home ground: {WEAK} (weak) vs {STRONG} (strong)", "",
         f"Development 5-fold CV, n={res['n']}; mean quality weak {res['q_weak']:.3f}, strong {res['q_strong']:.3f}; the strong "
         f"model is needed (it alone is right) on {res['share_strong_needed']:.1%} of prompts. Cost axis = share of calls to "
         "the strong model.", "",
         "| router | APGR | CPT(50%) | CPT(80%) | APGR minus topic routing (95% CI) |", "|---|---|---|---|---|",
         "| random | 0.500 | 0.50 | 0.80 | |"]
    for k in curves:
        r = res[k]
        ci = r["APGR_minus_topic_ci"]
        L.append(f"| {k} | {r['APGR']:.3f} | {r['CPT(50%)']:.2f} | {r['CPT(80%)']:.2f} | {r['APGR'] - res['topic_trained']['APGR']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    (out / "routellm.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
