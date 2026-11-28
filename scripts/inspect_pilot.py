"""Write reports/pilot_inspection.md: graded generations per dataset x arm for manual review,
plus per-dataset score, empty-output and truncation rates. Read this before the full labelling run.

  python scripts/inspect_pilot.py [--per 4]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.arms import load_pool  # noqa: E402
from llm_router.data.graders import grade  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=4)
    ap.add_argument("--regrade", action="store_true", help="re-run graders on stored outputs (after a grader fix)")
    a = ap.parse_args()
    bench = {r["id"]: r for r in read_jsonl(ROOT / "data" / "benchmark.jsonl")}
    pool = load_pool()
    stats = defaultdict(lambda: defaultdict(list))
    examples = defaultdict(list)
    for arm in pool.arm_ids:
        for g in read_jsonl(ROOT / "runs" / "labels" / f"{arm}.jsonl"):
            rec = bench.get(g["prompt_id"])
            if rec is None:
                continue
            score = grade(rec["grader"], g["text"], rec["gold"]).score if a.regrade else g["score"]
            src = rec["source"]
            stats[src][arm].append((score, not g["text"].strip(), g.get("finish_reason") == "length", g["completion_tokens"]))
            if len(examples[(src, arm)]) < a.per:
                examples[(src, arm)].append((rec, g, score))
    L = ["# Pilot inspection", "", "| source | arm | n | mean score | empty | truncated | mean out tokens |", "|---|---|---|---|---|---|---|"]
    for src in sorted(stats):
        for arm, rows in stats[src].items():
            sc = [r[0] for r in rows if r[0] is not None]
            L.append(f"| {src} | {arm} | {len(rows)} | {sum(sc) / max(len(sc), 1):.3f} | {sum(r[1] for r in rows)} | "
                     f"{sum(r[2] for r in rows)} | {sum(r[3] for r in rows) / len(rows):.0f} |")
    L += ["", "## Examples", ""]
    for (src, arm), exs in sorted(examples.items()):
        for rec, g, score in exs:
            L += [f"### {src} / {arm} / score={score}", "", "**user (truncated)**:", "", "```", rec["user"][:700], "```",
                  "**gold**: `" + str(rec["gold"])[:300].replace("`", "'") + "`", "", "**output**:", "", "```",
                  g["text"][:900], "```", f"details: {g.get('grade_details')}", ""]
    out = ROOT / "reports" / "pilot_inspection.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
