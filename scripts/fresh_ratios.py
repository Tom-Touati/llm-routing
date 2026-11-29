"""The three routing ratios and the standard metrics for each mode of a fresh-test decisions file.

  python scripts/fresh_ratios.py reports/answer_space/fresh/decisions.jsonl -> <same dir>/ratios.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.ratios import default_tau, ratios  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402


def main(path: str):
    rows = list(read_jsonl(path))
    arms = list(rows[0]["true_q"])
    Q = np.array([[np.nan if r["true_q"][a] is None else r["true_q"][a] for a in arms] for r in rows])
    L = np.array([[r["latency_s"][a] for a in arms] for r in rows])
    graders = {}
    for p in ("benchmark.jsonl", "benchmark_more.jsonl"):
        graders.update({r["id"]: r["grader"] for r in read_jsonl(ROOT / "data" / p)})
    tau = default_tau([graders[r["prompt_id"]] for r in rows])
    pool = load_pool(arm_ids=arms)
    params = [pool.models[pool.arm(a).model].params_b for a in arms]
    uc = [r["use_case"] for r in rows]
    res = {}
    for mode in rows[0]["chosen"]:
        ch = np.array([arms.index(r["chosen"][mode]) for r in rows])
        res[mode] = ratios(Q, L, ch, arms, params, tau, strata=uc)
    out = Path(path).parent
    (out / "ratios.json").write_text(json.dumps(res, indent=1))
    Lm = ["# Routing ratios per mode (fresh test)", "",
          "R1 = quality / heaviest model's; R2 = quality / cheapest satisfactory model's; R3 = latency / cheapest satisfactory "
          "model's (ratios of sums, 95% bootstrap CI).", "",
          "| mode | R1 quality vs heaviest | R2 quality vs cheapest satisfactory | R3 latency vs cheapest satisfactory | latency vs heaviest | routed = target |",
          "|---|---|---|---|---|---|"]
    f = lambda d: f"{d['value']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]"
    for m, r in res.items():
        Lm.append(f"| {m} | {f(r['quality_vs_heavy'])} | {f(r['quality_vs_target'])} | {f(r['latency_vs_target'])} | "
                  f"{f(r['latency_vs_heavy'])} | {r['routed_is_target']:.0%} |")
    r0 = next(iter(res.values()))
    Lm += ["", f"Heaviest model: {r0['heavy_arm']}. No model satisfactory on {r0['share_unsatisfiable']:.0%} of questions. "
           "Cheapest satisfactory model: " + ", ".join(f"{a} {s:.0%}" for a, s in r0["share_target_is"].items()) + "."]
    (out / "ratios.md").write_text("\n".join(Lm) + "\n", encoding="utf-8")
    print("\n".join(Lm))


if __name__ == "__main__":
    main(sys.argv[1])
