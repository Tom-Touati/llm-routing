"""Gap 8 report: memorisation of public benchmark questions (runs/contamination/<arm>.jsonl from contamination_probe.py).

  python scripts/contamination_report.py  -> reports/standard/contamination.{json,md}

Per model: share of questions whose true continuation (8 words in a row) the model reproduces, and the mean
longest-common-subsequence share, for public benchmark questions vs agent-written questions (never published).
Per dataset (all models pooled): where memorisation concentrates. Bootstrap CI on the public minus agent-written gap.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.io_utils import read_jsonl  # noqa: E402


def ci_diff(a, b, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(B)]
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def main():
    rows = [r for f in sorted((ROOT / "runs" / "contamination").glob("*.jsonl")) for r in read_jsonl(f)]
    res = {"per_model": {}, "per_dataset": {}}
    for arm in sorted({r["arm"] for r in rows}):
        pub = [r for r in rows if r["arm"] == arm and r["kind"] == "public"]
        agt = [r for r in rows if r["arm"] == arm and r["kind"] == "agent_written"]
        v = lambda rr, k: [float(r[k]) for r in rr]
        res["per_model"][arm] = {"n_public": len(pub), "n_agent": len(agt),
                                 "verbatim_public": float(np.mean(v(pub, "verbatim_8gram"))) if pub else None,
                                 "verbatim_agent": float(np.mean(v(agt, "verbatim_8gram"))) if agt else None,
                                 "lcs_public": float(np.mean(v(pub, "lcs_share"))) if pub else None,
                                 "lcs_agent": float(np.mean(v(agt, "lcs_share"))) if agt else None,
                                 "lcs_gap_ci": ci_diff(v(pub, "lcs_share"), v(agt, "lcs_share")) if pub and agt else None}
    by = defaultdict(list)
    for r in rows:
        by[r["source"] if r["kind"] == "public" else "agent_written"].append(r)
    for s, rr in sorted(by.items()):
        res["per_dataset"][s] = {"n": len(rr), "verbatim": float(np.mean([r["verbatim_8gram"] for r in rr])),
                                 "lcs": float(np.mean([r["lcs_share"] for r in rr]))}
    out = ROOT / "reports" / "standard"
    (out / "contamination.json").write_text(json.dumps(res, indent=1))
    L = ["# Memorisation of public benchmark questions (gap 8)", "",
         "Completion probe: each model continues the first half of a question; 'verbatim' = it reproduces 8 words in a row of "
         "the true continuation. Agent-written questions were never published, so they are the no-memorisation baseline.", "",
         "| model | verbatim, public | verbatim, agent-written | overlap (LCS), public | overlap, agent-written | LCS gap 95% CI |",
         "|---|---|---|---|---|---|"]
    for arm, v in res["per_model"].items():
        g = v["lcs_gap_ci"]
        L.append(f"| {arm} | {v['verbatim_public']:.1%} | {v['verbatim_agent']:.1%} | {v['lcs_public']:.3f} | {v['lcs_agent']:.3f} | "
                 + (f"[{g[0]:+.3f}, {g[1]:+.3f}]" if g else "") + " |")
    L += ["", "| dataset (all models) | n | verbatim | overlap (LCS) |", "|---|---|---|---|"]
    for s, v in sorted(res["per_dataset"].items(), key=lambda kv: -kv[1]["verbatim"]):
        L.append(f"| {s} | {v['n']} | {v['verbatim']:.1%} | {v['lcs']:.3f} |")
    (out / "contamination.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
