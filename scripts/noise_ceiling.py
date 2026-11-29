"""Gap 7: how much of the per-question signal is real? Uses the multi-sample labels (runs/labels_multi/, 600 first-wave
questions x 4 samples at temperature 0.7 x 5 arms) next to the greedy labels (runs/labels/).

  python scripts/noise_ceiling.py  -> reports/standard/noise_ceiling.{json,md}

1. Stability: share of (question, model) cells whose 4 samples disagree; greedy label vs the samples' majority.
2. Split-half reliability of the routing-relevant signal: relative profiles (score minus the question's mean over models)
   from samples {0,1} vs {2,3}; Pearson r, then Spearman-Brown for 4 samples. The share of profile variance that
   repeats is the ceiling for any router's per-question knowledge.
3. Oracles on the same 600 questions (path AUC, latency = greedy CPU-profile latency): on greedy labels, on one sample,
   and on success RATES (the expected-success oracle: the most a router that knew each model's true success rate on
   each question could reach, scored in expectation).
4. Our routers' out-of-fold predictions (reports/cv/qa_dev/oof.npz) scored against greedy labels and against rates.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import cv_lab  # noqa: E402
from llm_router.eval import curves as C  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402


def main():
    pool, data = cv_lab.load("auto_only")
    arms = list(data.arm_ids)
    ids = [l.strip() for l in open(ROOT / "data" / "multi_ids.txt") if l.strip()]
    pos = {str(i): k for k, i in enumerate(data.ids)}
    ids = [i for i in ids if i in pos]
    idx = np.array([pos[i] for i in ids])
    S = np.full((len(ids), len(arms), 4), np.nan)
    where = {i: k for k, i in enumerate(ids)}
    for a, arm in enumerate(arms):
        f = ROOT / "runs" / "labels_multi" / f"{arm}.jsonl"
        for r in read_jsonl(f) if f.exists() else []:
            if r["prompt_id"] in where and r["k"] < 4:
                S[where[r["prompt_id"]], a, r["k"]] = r["score"]
    keep = np.isfinite(S).all((1, 2))
    S, idx = S[keep], idx[keep]
    G = data.Q[idx]
    L = data.L[idx]
    rate = S.mean(2)
    res = {"n_questions": int(keep.sum()), "arms": arms}
    # 1. stability
    dis = ((S.min(2) != S.max(2))).mean()
    maj = (rate >= 0.5).astype(float)
    res["stability"] = {"cells_where_samples_disagree": float(dis),
                        "greedy_equals_sample_majority": float((np.round(G) == maj).mean()),
                        "per_arm_disagree": {a: float((S[:, k].min(1) != S[:, k].max(1)).mean()) for k, a in enumerate(arms)}}
    # 2. split-half reliability of relative profiles
    rel = lambda M: M - M.mean(1, keepdims=True)
    h1, h2 = rel(S[:, :, :2].mean(2)), rel(S[:, :, 2:].mean(2))
    r = float(np.corrcoef(h1.ravel(), h2.ravel())[0, 1])
    res["split_half"] = {"r_two_vs_two_samples": r, "spearman_brown_4_samples": 2 * r / (1 + r),
                         "per_arm_r": {a: float(np.corrcoef(h1[:, k], h2[:, k])[0, 1]) for k, a in enumerate(arms)}}
    # 3. oracles on the same questions
    lo, hi = C.latency_range(C.single_arm_policies(G, L, arms))

    def auc(q, Qeval):
        x, y, _ = C.path_curve(C.sweep_tradeoff("x", q, L, Qeval, L))
        return float(C.path_area(x, y, lo, hi))
    res["oracles"] = {"on_greedy_labels": auc(np.nan_to_num(G), G), "on_one_sample": auc(S[:, :, 0], S[:, :, 0]),
                      "on_success_rates (expected-success ceiling)": auc(rate, rate),
                      "best_single_on_rates": max(auc(np.eye(len(arms))[[k] * len(rate)], rate) for k in range(len(arms)))}
    # 4. our routers, scored against greedy labels and against success rates
    z = np.load(ROOT / "reports" / "cv" / "qa_dev" / "oof.npz", allow_pickle=False)
    routers = {}
    for fam in ("no_routing", "topic_trained", "fine_topic", "fine_resid_knn"):
        if f"{fam}__q" in z.files:
            q, lat = z[f"{fam}__q"][idx], z[f"{fam}__lat"][idx]
            xg, yg, _ = C.path_curve(C.sweep_tradeoff(fam, q, lat, G, L))
            xr, yr, _ = C.path_curve(C.sweep_tradeoff(fam, q, lat, rate, L))
            routers[fam] = {"vs_greedy": float(C.path_area(xg, yg, lo, hi)), "vs_rates": float(C.path_area(xr, yr, lo, hi))}
    res["routers"] = routers
    out = ROOT / "reports" / "standard"
    (out / "noise_ceiling.json").write_text(json.dumps(res, indent=1))
    st, sh, orc = res["stability"], res["split_half"], res["oracles"]
    Lm = ["# How much of the per-question signal is real? (label noise, gap 7)", "",
          f"{res['n_questions']} first-wave questions, 5 models, 4 samples each at temperature 0.7, plus the greedy label.", "",
          f"- Samples disagree on {st['cells_where_samples_disagree']:.0%} of (question, model) cells; the greedy label equals "
          f"the samples' majority on {st['greedy_equals_sample_majority']:.0%}.",
          f"- Split-half reliability of the routing-relevant profile: r = {sh['r_two_vs_two_samples']:.2f} between two pairs of "
          f"samples; {sh['spearman_brown_4_samples']:.2f} for four samples (Spearman-Brown). That is the share of per-question "
          "profile variance that repeats, the ceiling for any router's per-question knowledge.", "",
          "| oracle on these questions | path AUC |", "|---|---|"]
    Lm += [f"| {k} | {v:.4f} |" for k, v in orc.items()]
    Lm += ["", "| router (out-of-fold) | scored on greedy labels | scored on success rates |", "|---|---|---|"]
    Lm += [f"| {k} | {v['vs_greedy']:.4f} | {v['vs_rates']:.4f} |" for k, v in routers.items()]
    (out / "noise_ceiling.md").write_text("\n".join(Lm) + "\n", encoding="utf-8")
    print("\n".join(Lm))


if __name__ == "__main__":
    main()
