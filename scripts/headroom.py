"""Where is the lever? Decompose the gap between topic routing and the per-question oracle (first wave, auto-graded,
same prompts and folds as scripts/cv_lab.py; out-of-fold predictions from reports/cv/<tag>/oof.npz).

  python scripts/headroom.py [--oof-tag qa_dev]   -> reports/headroom/{headroom.json,headroom.md}

1. Ladder: no routing, topic, finer topic, best learned router, oracle (all path AUC over the same latency range).
2. Latency lever: the same routers given the TRUE answer length (perfect latency prediction).
3. Granularity lever: route by the average label of a group, groups from 8 topics -> 20 task types -> k-means
   clusters (50..800) -> single questions. In-sample (the group's own labels: an optimistic ceiling) and cross-fitted
   (labels from the other folds: what a router at that granularity can actually learn).
4. Noise: how much of the oracle's AUC is luck in single 0/1 draws. Parametric bootstrap: treat calibrated
   probabilities as the truth, draw 0/1 labels, compare the oracle on draws with an oracle that knows the probabilities.
5. Pool lever: oracle and topic AUC with each model removed; headroom per use case.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cv_lab  # noqa: E402
from llm_router.eval import curves as C  # noqa: E402


def auc_of(q, lat, Q, L, lo, hi, w=None):
    ps = C.sweep_tradeoff("x", q, lat, Q, L)
    x, y, _ = C.path_curve(ps, w)
    return float(C.path_area(x, y, lo, hi))


def group_means(groups, Q, idx_fit, idx_apply):
    """q for idx_apply rows = mean label of their group computed on idx_fit rows (fallback: overall mean)."""
    Qz = np.where(np.isfinite(Q), Q, np.nan)
    glob = np.nanmean(Qz[idx_fit], 0)
    out = np.tile(glob, (len(idx_apply), 1))
    g_fit = groups[idx_fit]
    means = {}
    for g in np.unique(g_fit):
        m = np.nanmean(Qz[idx_fit][g_fit == g], 0)
        means[g] = np.where(np.isfinite(m), m, glob)
    for k, i in enumerate(idx_apply):
        if groups[i] in means:
            out[k] = means[groups[i]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-tag", default="qa_dev")
    ap.add_argument("--sims", type=int, default=20)
    a = ap.parse_args()
    pool, data = cv_lab.load("auto_only")
    z = np.load(ROOT / "reports" / "cv" / a.oof_tag / "oof.npz", allow_pickle=False)
    assert (z["ids"] == data.ids).all()
    folds = z["folds"]
    oof = {k.split("__")[0]: {} for k in z.files if "__" in k}
    for k in z.files:
        if "__" in k:
            f, kind = k.split("__")
            oof[f][kind] = z[k]
    Q, L = data.Q, data.L
    Qz = np.where(np.isfinite(Q), Q, 0.0)
    singles = C.single_arm_policies(Q, L, data.arm_ids)
    lo, hi = C.latency_range(singles)
    n, A = Q.shape
    res = {"n": n, "arms": list(data.arm_ids), "latency_range": [lo, hi]}

    # 1-2. ladder, with predicted vs true latency
    ladder = {}
    for f in ("no_routing", "topic_trained", "fine_topic", "fine_resid_knn"):
        if f in oof:
            ladder[f] = {"pred_latency": auc_of(oof[f]["q"], oof[f]["lat"], Q, L, lo, hi),
                         "true_latency": auc_of(oof[f]["q"], L, Q, L, lo, hi)}
    ladder["oracle"] = {"true_latency": auc_of(Qz, L, Q, L, lo, hi)}
    best_single = max(range(A), key=lambda k: np.nanmean(Q[:, k]))
    res["ladder"] = ladder
    topic = ladder["topic_trained"]["pred_latency"]
    print("ladder", json.dumps(ladder, indent=0), flush=True)

    # 3. granularity: in-sample vs cross-fitted group routing (true latency, so only the quality lever moves)
    from sklearn.cluster import KMeans

    gran = {}
    groupings = {"use_case (8)": np.asarray(data.use_case), "source (20)": np.asarray(data.source)}
    for k in (50, 100, 200, 400, 800):
        groupings[f"kmeans {k}"] = KMeans(n_clusters=k, n_init=3, random_state=0).fit_predict(data.emb_q).astype(str)
    allidx = np.arange(n)
    for name, g in groupings.items():
        ins = group_means(g, Q, allidx, allidx)
        cf = np.zeros_like(Qz)
        for f in np.unique(folds):
            tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            cf[te] = group_means(g, Q, tr, te)
        gran[name] = {"in_sample": auc_of(ins, L, Q, L, lo, hi), "cross_fitted": auc_of(cf, L, Q, L, lo, hi)}
        print(name, gran[name], flush=True)
    gran["per question (oracle)"] = {"in_sample": ladder["oracle"]["true_latency"], "cross_fitted": None}
    res["granularity"] = gran

    # 4. noise: parametric bootstrap from calibrated probabilities (the best learned router's OOF predictions,
    #    recalibrated per arm by isotonic regression on the realised labels)
    from sklearn.isotonic import IsotonicRegression

    base = oof.get("fine_resid_knn", oof["topic_trained"])["q"]
    P = np.zeros_like(Qz)
    for k in range(A):
        m = np.isfinite(Q[:, k])
        P[:, k] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(base[m, k], Q[m, k]).predict(base[:, k])
    rng = np.random.default_rng(0)
    draws, know = [], []
    for _ in range(a.sims):
        Y = (rng.random(P.shape) < P).astype(float)
        draws.append(auc_of(Y, L, Y, L, lo, hi))           # oracle on noisy draws (what our oracle number is)
        know.append(auc_of(P, L, Y, L, lo, hi))            # router that knows the probabilities, scored on draws
    res["noise"] = {"oracle_on_draws": float(np.mean(draws)), "knows_probabilities": float(np.mean(know)),
                    "luck_inflation": float(np.mean(draws) - np.mean(know)),
                    "note": "probabilities = isotonic-calibrated OOF predictions of the best learned router; they are smoother than "
                            "the truth, so the inflation is an upper bound and the ceiling below a lower bound"}
    res["noise"]["ceiling_estimate"] = ladder["oracle"]["true_latency"] - res["noise"]["luck_inflation"]
    print("noise", res["noise"], flush=True)

    # 5. pool: remove one arm at a time; headroom by use case
    pool_l = {}
    for k, arm in enumerate(data.arm_ids):
        keep = [j for j in range(A) if j != k]
        Qs, Ls = Q[:, keep], L[:, keep]
        lo2, hi2 = C.latency_range(C.single_arm_policies(Qs, Ls, [data.arm_ids[j] for j in keep]))
        pool_l[f"without {arm}"] = {"oracle": auc_of(np.where(np.isfinite(Qs), Qs, 0), Ls, Qs, Ls, lo2, hi2),
                                    "topic": auc_of(oof["topic_trained"]["q"][:, keep], oof["topic_trained"]["lat"][:, keep], Qs, Ls, lo2, hi2)}
    res["pool"] = pool_l
    per_uc = {}
    for u in np.unique(data.use_case):
        w = (data.use_case == u).astype(float)
        per_uc[u] = {"n": int(w.sum()), "topic": auc_of(oof["topic_trained"]["q"], oof["topic_trained"]["lat"], Q, L, lo, hi, w),
                     "best_router": auc_of(oof["fine_resid_knn"]["q"], oof["fine_resid_knn"]["lat"], Q, L, lo, hi, w),
                     "oracle": auc_of(Qz, L, Q, L, lo, hi, w)}
    res["per_use_case"] = per_uc
    out = ROOT / "reports" / "headroom"
    out.mkdir(parents=True, exist_ok=True)
    (out / "headroom.json").write_text(json.dumps(res, indent=1, default=float))
    write_md(res, topic, out)


def write_md(res, topic, out):
    lad, gran, nz = res["ladder"], res["granularity"], res["noise"]
    L = ["# Where is the lever? Headroom above topic routing", "",
         f"First wave, auto-graded, n={res['n']}, out-of-fold predictions; path AUC over the same latency range. "
         f"Topic routing = {topic:.4f}.", "", "## 1-2. Ladder, and the latency lever", "",
         "| router | AUC (predicted latency) | AUC (true answer length) | gain vs topic |", "|---|---|---|---|"]
    for f, v in lad.items():
        p = v.get("pred_latency")
        L.append(f"| {f} | {'' if p is None else f'{p:.4f}'} | {v['true_latency']:.4f} | "
                 f"{'' if p is None else f'{p - topic:+.4f}'} |")
    L += ["", "## 3. Granularity lever (true latency; quality from group averages)", "",
          "| grouping | in-sample (ceiling) | cross-fitted (learnable) |", "|---|---|---|"]
    for g, v in gran.items():
        cf = v["cross_fitted"]
        L.append(f"| {g} | {v['in_sample']:.4f} | {'' if cf is None else f'{cf:.4f}'} |")
    L += ["", "## 4. Label noise", "",
          f"Oracle on single 0/1 draws {nz['oracle_on_draws']:.4f} vs a router that knows the success probabilities "
          f"{nz['knows_probabilities']:.4f}: about {nz['luck_inflation']:.3f} of the oracle's AUC is luck. "
          f"Ceiling estimate {nz['ceiling_estimate']:.4f} ({nz['note']}).", "",
          "## 5. Model pool", "", "| pool | oracle | topic | headroom |", "|---|---|---|---|"]
    for k, v in res["pool"].items():
        L.append(f"| {k} | {v['oracle']:.4f} | {v['topic']:.4f} | {v['oracle'] - v['topic']:.4f} |")
    L += ["", "| use case | n | topic | best router | oracle | headroom |", "|---|---|---|---|---|---|"]
    for u, v in res["per_use_case"].items():
        L.append(f"| {u} | {v['n']} | {v['topic']:.4f} | {v['best_router']:.4f} | {v['oracle']:.4f} | {v['oracle'] - v['topic']:.4f} |")
    (out / "headroom.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
