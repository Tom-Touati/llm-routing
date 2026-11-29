"""The latency lever: how well can each model's answer length be predicted, and what is it worth for routing?
Same prompts and folds as cv_lab (first wave, auto-graded). For each length model, out-of-fold R2 on log tokens per
arm, and path AUC when combined with the quality predictions of topic routing and of the best learned router
(out-of-fold, from reports/cv/<tag>/oof.npz). Writes reports/headroom/length.{json,md}.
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
from llm_router.eval import curves as C  # noqa: E402
from llm_router.policy import predicted_latency  # noqa: E402
from llm_router.routers.tokens import TokenModel  # noqa: E402

pool, data = cv_lab.load("auto_only")
z = np.load(ROOT / "reports" / "cv" / "qa_dev" / "oof.npz", allow_pickle=False)
folds = z["folds"]
Q, L = data.Q, data.L
lo, hi = C.latency_range(C.single_arm_policies(Q, L, data.arm_ids))


def auc(q, lat):
    x, y, _ = C.path_curve(C.sweep_tradeoff("x", q, lat, Q, L))
    return float(C.path_area(x, y, lo, hi))


qs = {"topic quality": z["topic_trained__q"], "best router quality": z["fine_resid_knn__q"]}
base = auc(z["topic_trained__q"], z["topic_trained__lat"])
res = {}
for kind in ("mean", "knn", "ridge", "blend"):
    tok = np.zeros_like(data.T, dtype=float)
    for f in np.unique(folds):
        tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        tok[te] = TokenModel(kind).fit(data.subset(tr)).predict(data.subset(te))
    lt, tt = np.log1p(tok), np.log1p(data.T)
    r2 = (1 - ((tt - lt) ** 2).mean(0) / tt.var(0)).round(3).tolist()
    lat = predicted_latency(pool, data.arm_ids, data.prompt_tokens, tok)
    res[kind] = {"r2_log_tokens": dict(zip(data.arm_ids, r2)), **{k: auc(q, lat) - base for k, q in qs.items()}}
    print(kind, res[kind], flush=True)
res["true lengths"] = {k: auc(q, L) - base for k, q in qs.items()}
out = ROOT / "reports" / "headroom"
out.mkdir(parents=True, exist_ok=True)
(out / "length.json").write_text(json.dumps(res, indent=1))
Lm = ["# The latency lever: answer-length prediction", "", "AUC gain over topic routing as shipped (topic quality + mean lengths).", "",
      "| length model | R2 log tokens (" + ", ".join(data.arm_ids) + ") | topic quality | best router quality |", "|---|---|---|---|"]
for k, v in res.items():
    r = ", ".join(f"{x:.2f}" for x in v["r2_log_tokens"].values()) if "r2_log_tokens" in v else ""
    Lm.append(f"| {k} | {r} | {v['topic quality']:+.4f} | {v['best router quality']:+.4f} |")
(out / "length.md").write_text("\n".join(Lm) + "\n", encoding="utf-8")
print("\n".join(Lm))
