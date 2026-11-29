"""Requirement-level diagnostics: reports/facets/facets.md + figures.

  python scripts/facet_report.py

Inputs: runs/facets/decomp.jsonl (question -> typed requirements), runs/facets/grades.jsonl
(answer x requirement verdicts with hallucination / vagueness flags).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.facets import REQUIREMENT_TYPES  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
OURS, BASIC = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.edgecolor": "#c3c2b7",
                     "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def main():
    out = ROOT / "reports" / "facets"
    out.mkdir(parents=True, exist_ok=True)
    decomp = list(read_jsonl(ROOT / "runs" / "facets" / "decomp.jsonl"))
    grades = list(read_jsonl(ROOT / "runs" / "facets" / "grades.jsonl"))
    types = [t for t in REQUIREMENT_TYPES]
    L = ["# Requirement-level diagnostics", "",
         f"{len(decomp)} questions broken into typed requirements; {len(grades)} answers graded requirement by requirement.", ""]

    # requirement mix per use case
    mix = defaultdict(Counter)
    for d in decomp:
        for r in d["requirements"]:
            mix[d["use_case"]][r["type"]] += 1
    nreq = Counter(d["n_requirements"] for d in decomp)
    L += ["## What questions ask for", "", f"Requirements per question: " + ", ".join(f"{k}: {v}" for k, v in sorted(nreq.items())), "",
          "| use case | " + " | ".join(t for t in types if any(mix[u][t] for u in mix)) + " |",
          "|---|" + "---|" * sum(1 for t in types if any(mix[u][t] for u in mix))]
    used = [t for t in types if any(mix[u][t] for u in mix)]
    for uc in sorted(mix):
        tot = sum(mix[uc].values())
        L.append(f"| {uc} | " + " | ".join(f"{mix[uc][t] / tot:.0%}" if mix[uc][t] else "" for t in used) + " |")

    if not grades:
        (out / "facets.md").write_text("\n".join(L), encoding="utf-8")
        print("no grades yet; wrote mix only")
        return

    arms = sorted({g["arm"] for g in grades})
    stats = {a: defaultdict(lambda: Counter()) for a in arms}
    per_answer = defaultdict(list)
    for g in grades:
        for it in g["items"]:
            c = stats[g["arm"]][it["type"]]
            c["n"] += 1
            c[it["verdict"]] += 1
            c["halluc"] += it["hallucinated"]
            c["vague"] += it["vague"]
        frac = np.mean([{"addressed": 1, "partial": 0.5, "missed": 0}[it["verdict"]] for it in g["items"]])
        if g.get("auto_score") is not None:
            per_answer["frac"].append(frac)
            per_answer["auto"].append(g["auto_score"])

    used_g = [t for t in types if sum(stats[a][t]["n"] for a in arms) >= 15]
    M = np.array([[(stats[a][t]["missed"] + 0.5 * stats[a][t]["partial"]) / max(stats[a][t]["n"], 1) for t in used_g] for a in arms])
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * len(used_g), 0.55 * len(arms) + 1.6))
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=max(0.6, float(M.max())), aspect="auto")
    for i in range(len(arms)):
        for j in range(len(used_g)):
            v = M[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color="#ffffff" if v > 0.35 else INK)
    ax.set_xticks(range(len(used_g)), [t.replace("_", "\n") for t in used_g], fontsize=8)
    ax.set_yticks(range(len(arms)), arms)
    ax.set_title("Share of requirements missed (partial = half), by model and requirement type")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(out / "failure_heatmap.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(arms))
    h = [sum(stats[a][t]["halluc"] for t in types) / max(sum(stats[a][t]["n"] for t in types), 1) for a in arms]
    v = [sum(stats[a][t]["vague"] for t in types) / max(sum(stats[a][t]["n"] for t in types), 1) for a in arms]
    ax.bar(x - 0.19, h, 0.36, color=OURS, label="hallucinated")
    ax.bar(x + 0.19, v, 0.36, color=BASIC, label="vague")
    ax.set_xticks(x, arms, fontsize=8)
    ax.set_ylabel("share of requirements")
    ax.set_title("Hallucination and vagueness by model")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color=GRID)
    fig.tight_layout()
    fig.savefig(out / "halluc_vague.png", dpi=160)
    plt.close(fig)

    L += ["", "## Where each model fails", "", "![failure heatmap](failure_heatmap.png)", "",
          "| model | requirements | addressed | partial | missed | hallucinated | vague |", "|---|---|---|---|---|---|---|"]
    for a in arms:
        tot = Counter()
        for t in types:
            tot.update(stats[a][t])
        n = max(tot["n"], 1)
        L.append(f"| {a} | {tot['n']} | {tot['addressed'] / n:.0%} | {tot['partial'] / n:.0%} | {tot['missed'] / n:.0%} | "
                 f"{tot['halluc'] / n:.0%} | {tot['vague'] / n:.0%} |")
    L += ["", "![hallucination and vagueness](halluc_vague.png)", ""]
    if per_answer["frac"]:
        r = float(np.corrcoef(per_answer["frac"], per_answer["auto"])[0, 1])
        L += [f"Sanity check: share of requirements met vs the automatic grader's score, Pearson r = {r:.2f} "
              f"over {len(per_answer['frac'])} auto-graded answers.", ""]
    best = {t: max(arms, key=lambda a: stats[a][t]["addressed"] / max(stats[a][t]["n"], 1)) for t in used_g}
    L += ["## Best model per requirement type", "", "| requirement type | best model | addressed |", "|---|---|---|"]
    for t in used_g:
        a = best[t]
        L.append(f"| {t} | {a} | {stats[a][t]['addressed'] / max(stats[a][t]['n'], 1):.0%} |")
    L += ["", "Cells hold about 25 questions per use case, so per-type differences of under ~15 points are noise.", ""]
    agr = ROOT / "reports" / "audit" / "agreement.json"
    if agr.exists():
        g = json.loads(agr.read_text())
        L += ["## Independent audit (blind Claude annotators)", "",
              f"{g['n_answers']} graded answers ({g['n_requirements']} requirements), stratified by use case, re-graded blind "
              "by Claude subagents (`scripts/audit_tools.py`).", "",
              f"* Requirement verdict agreement {g['verdict_agreement']:.0%}, Cohen's kappa {g['verdict_kappa']:.2f}; "
              "the auditor is slightly stricter (most disagreements are local 'addressed' or 'missed' vs audit 'partial').",
              f"* Hallucination flag agreement {g['hallucination_flag_agreement']:.0%}; vagueness {g['vague_flag_agreement']:.0%}.",
              f"* Breakdowns judged reasonable: {g['decomposition_judged_ok']:.0%}. Weakest on drafting (exact format and keyword "
              "constraints left out) and context Q&A; complete on summarisation and triage.", ""]
    (out / "facets.md").write_text("\n".join(L), encoding="utf-8")
    json.dump({a: {t: dict(stats[a][t]) for t in types if stats[a][t]["n"]} for a in arms},
              open(out / "facet_stats.json", "w"), indent=1)
    print(f"wrote {out / 'facets.md'}")


if __name__ == "__main__":
    main()
