"""Gaps 9-10 (docs/gap_analysis.md): calibration of predicted success probabilities, and sensitivity of the gain over
topic routing to the traffic mix. Development CV, first wave, out-of-fold predictions (reports/cv/<tag>/oof.npz).

  python scripts/calibration_mix.py [--tags qa_dev spaces]   -> reports/standard/calibration_mix.{json,md}

Calibration (pass/fail prompts only): per arm, ECE over 10 equal-width bins, Brier score, and the reliability table.
Recalibration: per-arm isotonic regression fitted on the OTHER folds' out-of-fold predictions; effect on path AUC.
Traffic mix: path-AUC gain vs topic_trained when prompts are reweighted so use cases follow a scenario mix
(stratified bootstrap within use case, B=1000).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import cv_lab  # noqa: E402
from llm_router.eval import curves as C  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402

FAMS = ["topic_trained", "fine_topic", "fine_resid_knn", "fine_resid_knn_ridgelen", "topic_trained_ridgelen"]
SCENARIOS = {
    "as sampled (micro)": None,
    "uniform over use cases (macro)": {},
    "developer-heavy": {"developer": 0.4},
    "support-heavy": {"triage_extraction": 0.3, "knowledge_qa_context": 0.3},
    "analyst-heavy": {"analyst": 0.4},
    "agents (tool calling)": {"tool_calling": 0.4},
}


def scenario_weights(uc: np.ndarray, spec) -> np.ndarray:
    ucs = sorted(set(uc))
    if spec is None:
        return np.ones(len(uc))
    rest = (1 - sum(spec.values())) / max(len(ucs) - len(spec), 1)
    target = {u: spec.get(u, rest) for u in ucs}
    cnt = {u: (uc == u).sum() for u in ucs}
    return np.array([target[u] / cnt[u] for u in uc]) * len(uc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["qa_dev", "spaces"])
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    pool, data = cv_lab.load("auto_only")
    oof, folds = {}, None
    for t in a.tags:
        f = ROOT / "reports" / "cv" / t / "oof.npz"
        if f.exists():
            z = np.load(f, allow_pickle=False)
            folds = z["folds"]
            for fam in FAMS:
                if f"{fam}__q" in z.files and fam not in oof:
                    oof[fam] = (z[f"{fam}__q"], z[f"{fam}__lat"])
    Q, L, uc = data.Q, data.L, np.asarray(data.use_case)
    graders = {r["id"]: r["grader"] for r in read_jsonl(ROOT / "data" / "benchmark.jsonl")}
    binary = np.array([graders[i] not in ("squad_f1", "ifeval", "json_match") for i in data.ids])
    lo, hi = C.latency_range(C.single_arm_policies(Q, L, data.arm_ids))

    def auc(q, lat, w=None):
        x, y, _ = C.path_curve(C.sweep_tradeoff("x", q, lat, Q, L), w)
        return float(C.path_area(x, y, lo, hi))

    res = {"calibration": {}, "recalibrated_auc": {}, "mix": {}}
    for fam, (q, lat) in oof.items():
        rows = {}
        qc = np.zeros_like(q)
        for k, arm in enumerate(data.arm_ids):
            m = binary & np.isfinite(Q[:, k])
            p, y = np.clip(q[m, k], 0, 1), Q[m, k]
            bins = np.minimum((p * 10).astype(int), 9)
            table = [{"bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}", "n": int((bins == b).sum()),
                      "predicted": float(p[bins == b].mean()) if (bins == b).any() else None,
                      "observed": float(y[bins == b].mean()) if (bins == b).any() else None} for b in range(10)]
            ece = float(sum(abs(t["predicted"] - t["observed"]) * t["n"] for t in table if t["n"]) / len(p))
            rows[arm] = {"ECE": ece, "Brier": float(((p - y) ** 2).mean()), "mean_pred": float(p.mean()),
                         "mean_obs": float(y.mean()), "reliability": table}
            for f in np.unique(folds):                      # cross-fitted isotonic recalibration
                tr, te = (folds != f) & np.isfinite(Q[:, k]), folds == f
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(q[tr, k], Q[tr, k])
                qc[te, k] = iso.predict(q[te, k])
        res["calibration"][fam] = rows
        res["recalibrated_auc"][fam] = {"raw": auc(q, lat), "isotonic": auc(qc, lat)}
        print(fam, {a: round(r["ECE"], 3) for a, r in rows.items()}, res["recalibrated_auc"][fam], flush=True)
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(uc == u) for u in sorted(set(uc))]
    boots = [np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(a.B)]
    for name, spec in SCENARIOS.items():
        w = scenario_weights(uc, spec)
        base = auc(*oof["topic_trained"], w)
        row = {}
        for fam in oof:
            if fam == "topic_trained":
                continue
            d = []
            for idx in boots[:300]:
                wb = np.bincount(idx, minlength=len(uc)) * w
                d.append(auc(*oof[fam], wb) - auc(*oof["topic_trained"], wb))
            row[fam] = {"gain": auc(*oof[fam], w) - base, "ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}
        res["mix"][name] = row
        print(name, {f: round(v["gain"], 4) for f, v in row.items()}, flush=True)
    out = ROOT / "reports" / "standard"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration_mix.json").write_text(json.dumps(res, indent=1))
    Lm = ["# Calibration and traffic mix (development CV, first wave, out-of-fold)", "",
          "## Calibration of predicted success probabilities (pass/fail prompts)", "",
          "| router | " + " | ".join(f"ECE {a}" for a in data.arm_ids) + " | path AUC raw | after isotonic recalibration |",
          "|---|" + "---|" * (len(data.arm_ids) + 2)]
    for fam, rows in res["calibration"].items():
        ra = res["recalibrated_auc"][fam]
        Lm.append(f"| {fam} | " + " | ".join(f"{rows[a]['ECE']:.3f}" for a in data.arm_ids) + f" | {ra['raw']:.4f} | {ra['isotonic']:.4f} |")
    Lm += ["", "## Gain over topic routing under different traffic mixes (path AUC, 95% CI)", "",
           "| traffic mix | " + " | ".join(f for f in oof if f != "topic_trained") + " |", "|---|" + "---|" * (len(oof) - 1)]
    for name, row in res["mix"].items():
        Lm.append(f"| {name} | " + " | ".join(f"{v['gain']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]" for v in row.values()) + " |")
    (out / "calibration_mix.md").write_text("\n".join(Lm) + "\n", encoding="utf-8")
    print("\n".join(Lm))


if __name__ == "__main__":
    main()
