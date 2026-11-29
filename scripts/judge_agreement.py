"""Judge validation and inter-judge agreement -> reports/judges/agreement.{json,md}

  python scripts/judge_agreement.py

* Validation: on prompts with an automatic grader (execution, exact/numeric match, IFEval), how well
  does each judge's 1-5 correctness score recover the automatic pass/fail? (AUC, Spearman, accuracy
  of "correctness >= 3" as a pass prediction.)
* Inter-judge: on (prompt, arm) pairs judged by both families, Spearman and quadratic-weighted kappa
  of correctness, and share within one point.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.io_utils import read_jsonl  # noqa: E402

JUDGES = ["gpt-oss-20b", "phi-4"]
DIMS = ["correctness", "completeness", "concision"]


def load(judge: str) -> dict:
    rows = {}
    for p in sorted((ROOT / "runs" / "judge").glob(f"{judge}__*.jsonl")):
        for r in read_jsonl(p):
            if r.get("correctness") is not None:
                rows[(r["prompt_id"], r["arm"])] = r
    return rows


def main():
    out = ROOT / "reports" / "judges"
    out.mkdir(parents=True, exist_ok=True)
    data = {j: load(j) for j in JUDGES}
    res = {"validation": {}, "inter_judge": {}}
    L = ["# Judge validation and agreement", ""]
    L += ["## Against automatic graders", "",
          "Prompts that have an automatic grader, so the judge's verdict can be checked against ground truth.", "",
          "| judge | n | AUC (correctness vs auto pass) | Spearman | accuracy of correctness >= 3 |", "|---|---|---|---|---|"]
    for j in JUDGES:
        v = [r for r in data[j].values() if r.get("mode") == "validation" and r.get("auto_score") is not None]
        if len(v) < 10:
            continue
        c = np.array([r["correctness"] for r in v], float)
        a = np.array([r["auto_score"] for r in v], float)
        y = (a >= 0.5).astype(int)
        auc = roc_auc_score(y, c) if 0 < y.sum() < len(y) else float("nan")
        rho = spearmanr(c, a).statistic
        acc = float(((c >= 3).astype(int) == y).mean())
        res["validation"][j] = {"n": len(v), "auc": auc, "spearman": rho, "accuracy_ge3": acc, "auto_pass_rate": float(y.mean())}
        L.append(f"| {j} | {len(v)} | {auc:.2f} | {rho:.2f} | {acc:.0%} |")
    a, b = JUDGES
    common = sorted(set(data[a]) & set(data[b]))
    L += ["", "## Between judge families", "", f"{len(common)} answers judged by both {a} and {b}.", "",
          "| dimension | Spearman | weighted kappa | within 1 point | mean " + a + " | mean " + b + " |", "|---|---|---|---|---|---|"]
    for d in DIMS:
        pairs = [(data[a][k].get(d), data[b][k].get(d)) for k in common]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        if len(pairs) < 10:
            continue
        x, y = np.array(pairs, float).T
        kap = cohen_kappa_score(x.astype(int), y.astype(int), weights="quadratic")
        res["inter_judge"][d] = {"n": len(pairs), "spearman": spearmanr(x, y).statistic, "weighted_kappa": kap,
                                 "within_1": float((np.abs(x - y) <= 1).mean()), "mean_a": x.mean(), "mean_b": y.mean()}
        L.append(f"| {d} | {spearmanr(x, y).statistic:.2f} | {kap:.2f} | {(np.abs(x - y) <= 1).mean():.0%} | {x.mean():.2f} | {y.mean():.2f} |")
    (out / "agreement.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "agreement.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
