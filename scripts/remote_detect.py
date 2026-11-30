"""Which detector recognises questions from a never-seen dataset? (leave one dataset out)

  python scripts/remote_detect.py   -> reports/remote/detectors.{json,md}

For each training dataset left out: detectors fitted on the rest; "remote" = the left-out dataset's questions,
"familiar" = fresh-test questions of the other datasets (held out, but of kinds the router has seen).
Detectors (higher score = more remote):
  knn1, knn5         1 - cosine similarity to the closest / mean of the 5 closest training questions
  local_knn5         knn5 relative to the training neighbours' own knn5 (a local-density ratio, LOF-like)
  mahalanobis        distance to the training embedding distribution (shrunk covariance)
  class_mahalanobis  distance to the closest use-case mean, shared covariance (Lee et al. 2018)
Thresholds come from the requirement "at most p of familiar questions flagged", set on an inner validation split
of the fold's training data (never on the evaluated questions). Reported: AUROC remote vs familiar, and the share of
remote questions caught at p = 5%, 10%, 20%, with the familiar share actually flagged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.experiment import concat_data  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402

OUT = ROOT / "reports" / "remote"
P = [0.05, 0.10, 0.20]


def topk_sim(ref, X, k):
    out = np.empty(len(X))
    for s in range(0, len(X), 512):
        S = X[s:s + 512] @ ref.T
        out[s:s + 512] = np.sort(S, axis=1)[:, -k:].mean(1)
    return out


class Detectors:
    def __init__(self, E, uc):
        self.E = E
        self.lw = LedoitWolf().fit(E)
        self.prec = self.lw.precision_
        self.mu = E.mean(0)
        self.classes = {c: E[uc == c].mean(0) for c in np.unique(uc)}
        # each training point's own knn5 similarity (leave itself out) for the local ratio
        own = np.empty(len(E))
        for s in range(0, len(E), 512):
            S = E[s:s + 512] @ E.T
            for j in range(S.shape[0]):
                S[j, s + j] = -1
            own[s:s + 512] = np.sort(S, axis=1)[:, -5:].mean(1)
        self.own = own

    def scores(self, X):
        out = {"knn1": 1 - topk_sim(self.E, X, 1), "knn5": 1 - topk_sim(self.E, X, 5)}
        nb = np.empty(len(X))
        for s in range(0, len(X), 512):
            S = X[s:s + 512] @ self.E.T
            idx = np.argsort(S, axis=1)[:, -5:]
            nb[s:s + 512] = self.own[idx].mean(1)
        out["local_knn5"] = (1 - topk_sim(self.E, X, 5)) / np.maximum(1e-6, 1 - nb)
        D = X - self.mu
        out["mahalanobis"] = np.einsum("ij,jk,ik->i", D, self.prec, D)
        out["class_mahalanobis"] = np.min(np.stack([np.einsum("ij,jk,ik->i", X - m, self.prec, X - m)
                                                    for m in self.classes.values()]), 0)
        return out


def main():
    arms = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]
    pool = load_pool(arm_ids=arms)
    emb = ("BAAI/bge-small-en-v1.5", "fastembed")
    d1, _ = build_router_data(pool, arms, quality_source="auto_only", embedder=emb)
    d2, _ = build_router_data(pool, arms, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=emb)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    s2 = np.array([split[i] for i in d2.ids])
    train = concat_data(d1, d2.subset(np.flatnonzero(s2 == "train")))
    fresh = d2.subset(np.flatnonzero(s2 == "fresh_test"))
    names = ["knn1", "knn5", "local_knn5", "mahalanobis", "class_mahalanobis"]
    pooled = {nm: {"rem": [], "fam": []} for nm in names}
    caught = {nm: {p: [] for p in P} for nm in names}
    famflag = {nm: {p: [] for p in P} for nm in names}
    per_ds = {}
    for src in sorted(set(train.source)):
        trm = train.source != src
        Etr, uctr = train.emb[trm], train.use_case[trm]
        idx_tr = np.flatnonzero(trm)
        inner = split_assign(train.ids[idx_tr], uctr, seed=14, frac=(0.82, 0.18, 0.0))
        a, b = inner == "train", inner == "val"
        det_in = Detectors(Etr[a], uctr[a])
        val_scores = det_in.scores(Etr[b])
        det = Detectors(Etr, uctr)
        rem = det.scores(train.emb[train.source == src])
        fam = det.scores(fresh.emb[fresh.source != src])
        per_ds[src] = {}
        for nm in names:
            pooled[nm]["rem"].append(rem[nm])
            pooled[nm]["fam"].append(fam[nm])
            per_ds[src][nm] = float(roc_auc_score(np.r_[np.ones(len(rem[nm])), np.zeros(len(fam[nm]))], np.r_[rem[nm], fam[nm]]))
            for p in P:
                t = np.quantile(val_scores[nm], 1 - p)
                caught[nm][p].append(rem[nm] > t)
                famflag[nm][p].append(float((fam[nm] > t).mean()))
        print(src, {nm: round(per_ds[src][nm], 2) for nm in names}, flush=True)
    res = {"per_dataset_auroc": per_ds, "detectors": {}}
    for nm in names:
        r, f = np.concatenate(pooled[nm]["rem"]), np.concatenate(pooled[nm]["fam"])
        res["detectors"][nm] = {"auroc_pooled": float(roc_auc_score(np.r_[np.ones(len(r)), np.zeros(len(f))], np.r_[r, f])),
                                "auroc_mean_per_dataset": float(np.mean([per_ds[s][nm] for s in per_ds])),
                                **{f"caught_at_{int(p * 100)}pct": float(np.concatenate(caught[nm][p]).mean()) for p in P},
                                **{f"familiar_flagged_at_{int(p * 100)}pct": float(np.mean(famflag[nm][p])) for p in P}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "detectors.json").write_text(json.dumps(res, indent=1))
    md = ["# Recognising questions from a never-seen dataset (leave one dataset out)", "",
          "AUROC: 0.5 = no better than chance, 1 = perfect. 'Caught at p': share of the unseen dataset's questions "
          "flagged when the threshold is set (on validation) to flag p of familiar questions; in brackets the familiar "
          "share actually flagged on held-out questions.", "",
          "| detector | AUROC (pooled) | AUROC (mean per dataset) | caught at 5% | caught at 10% | caught at 20% |",
          "|---|---|---|---|---|---|"]
    for nm, d in res["detectors"].items():
        md.append(f"| {nm} | {d['auroc_pooled']:.3f} | {d['auroc_mean_per_dataset']:.3f} | " + " | ".join(
            f"{d[f'caught_at_{int(p * 100)}pct']:.0%} ({d[f'familiar_flagged_at_{int(p * 100)}pct']:.0%})" for p in P) + " |")
    md += ["", "| held-out dataset | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for s, d in per_ds.items():
        md.append(f"| {s} | " + " | ".join(f"{d[nm]:.2f}" for nm in names) + " |")
    (OUT / "detectors.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
