"""Render reports/<stage>/results.md and figures from results.json.

  python scripts/make_report.py reports/test
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference palette (dataviz skill): slot 1 blue = ours, slot 2 orange = pre-registered rival (trained topic routing), muted ink for references.
OURS, BASIC, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "legend.frameon": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})

PRETTY = {"no_routing": "No routing (arm averages)", "rules_length": "Rules: prompt length", "rules_keywords": "Rules: keywords",
          "topic_zeroshot": "Topic routing (zero-shot)", "topic_trained": "Topic routing (trained)",
          "topic_gold": "Topic routing (true topics, upper bound)", "routellm_bert": "RouteLLM BERT (published)",
          "topic_archrouter": "Arch-Router topics (published)", "knn_global_prior": "kNN, global prior (ablation)", "knn": "kNN + topic prior",
          "logreg_emb": "Logistic (embeddings)", "mlp": "MLP", "mf": "Matrix factorisation", "ensemble": "Ensemble",
          "cascade": "Logprob cascade", "oracle": "Oracle"}


def pretty(f):
    return PRETTY.get(f, f)


def fig_curves(r, out):
    m = r["main"]
    sel, sb = m["selected_learned"], m["rival"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    c = m["curves"]
    ax.plot(c["oracle"]["lat"], c["oracle"]["q"], color=MUTED, lw=1.2, ls=":", label="Oracle (upper bound)")
    ax.plot(c["no_routing"]["lat"], c["no_routing"]["q"], color=MUTED, lw=1.5, ls="--", label=pretty("no_routing"))
    rules = max([f for f in ("rules_length", "rules_keywords") if f in m["summary"]], key=lambda f: m["summary"][f]["auc"], default=None)
    if rules:
        ax.plot(c[rules]["lat"], c[rules]["q"], color=AQUA, lw=1.5, label=f"Best rules: {pretty(rules)}")
    if "topic_gold" in c:
        ax.plot(c["topic_gold"]["lat"], c["topic_gold"]["q"], color=BASIC, lw=1.2, ls="--", label=pretty("topic_gold"))
    ax.plot(c[sb]["lat"], c[sb]["q"], color=BASIC, lw=2, label=f"Rival: {pretty(sb)}")
    ax.plot(c[sel]["lat"], c[sel]["q"], color=OURS, lw=2, label=f"Ours: {pretty(sel)}")
    for lab, v in m["single_arms"].items():
        ax.plot(v["latency_s"], v["quality"], "o", ms=7, color=INK2, mec=SURFACE, mew=2, zorder=5)
        ax.annotate(lab.replace("always:", ""), (v["latency_s"], v["quality"]), textcoords="offset points",
                    xytext=(6, -12), fontsize=8, color=INK2)
    ax.set_xlabel("Mean latency per question on laptop CPU (s)")
    ax.set_ylabel("Mean quality (0-1)")
    ax.set_xlim(left=0)
    ax.set_title("Quality vs latency on the held-out test set")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=160)
    plt.close(fig)


def fig_per_use_case(r, out):
    m = r["main"]
    sel = m["selected_learned"]
    rows = [(uc, v[f"{sel}_vs_rival"]) for uc, v in m["per_use_case"].items() if f"{sel}_vs_rival" in v]
    rows.sort(key=lambda t: t[1]["diff"])
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(rows) + 1.3))
    for i, (uc, v) in enumerate(rows):
        lo, hi = v["ci"]
        ax.barh(i, v["diff"], height=0.55, color=OURS if v["verdict"] == "win" else (BASIC if v["verdict"] == "loss" else AXIS))
        ax.plot([lo, hi], [i, i], color=INK2, lw=1.2)
        ax.text(max(hi, 0) + 0.002, i, f"{v['diff']:+.3f}  {v['verdict']}", va="center", fontsize=8, color=INK2)
    ax.axvline(0, color=AXIS, lw=1)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=OURS, label="ours wins (CI > 0)"), Patch(color=AXIS, label="tie (CI spans 0)"),
                       Patch(color=BASIC, label="basic wins (CI < 0)")], fontsize=8, loc="lower right")
    ax.set_yticks(range(len(rows)), [u for u, _ in rows])
    ax.set_xlabel(f"AUC gain of {pretty(sel)} over {pretty(m['rival'])} (95% bootstrap CI)")
    ax.set_title("Where the learned router wins, ties or loses")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "per_use_case.png", dpi=160)
    plt.close(fig)


def fig_modes(r, out):
    ours, basic = r["modes"]["ours"], r["modes"]["basic"]
    modes = list(ours)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for ax, key, lab in ((axes[0], "quality", "Mean quality"), (axes[1], "latency_mean_s", "Mean latency (s)")):
        xs = range(len(modes))
        ax.bar([x - 0.19 for x in xs], [ours[m][key] for m in modes], width=0.36, color=OURS, label="Ours")
        ax.bar([x + 0.19 for x in xs], [basic[m][key] for m in modes], width=0.36, color=BASIC, label="Topic routing (trained)")
        ax.set_xticks(list(xs), modes)
        ax.set_title(lab)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Routing modes on the test set (same modes, same thresholds)", x=0.02, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "modes.png", dpi=160)
    plt.close(fig)


def fig_learning(r, out):
    lc = r.get("learning_curve")
    if not lc:
        return
    sel, sb = r["main"]["selected_learned"], r["main"]["rival"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    n = [p["n_train"] for p in lc]
    for f, color, ls in ((sel, OURS, "-"), (sb, BASIC, "-"), ("no_routing", MUTED, "--")):
        if f in lc[0]:
            ax.plot(n, [p[f] for p in lc], color=color, lw=2, ls=ls, marker="o", ms=5, label=pretty(f))
    ax.set_xscale("log")
    ax.set_xlabel("Labelled training prompts")
    ax.set_ylabel("Test AUC")
    ax.set_title("How much labelled data does routing need?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=160)
    plt.close(fig)


def fig_louco(r, out):
    lo = r.get("leave_one_use_case_out")
    if not lo:
        return
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(lo) + 1.3))
    for i, v in enumerate(lo):
        a, b = v["gain_vs_no_routing_ci"]
        ax.barh(i, v["gain_vs_no_routing"], height=0.55, color=OURS)
        ax.plot([a, b], [i, i], color=INK2, lw=1.2)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(range(len(lo)), [v["held_out"] for v in lo])
    ax.set_xlabel("AUC gain over no routing when this use case is absent from training (95% CI)")
    ax.set_title("Generalisation to an unseen internal tool")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "louco.png", dpi=160)
    plt.close(fig)


def fmt_ci(c):
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def write_md(r, out):
    m = r["main"]
    sel, sb = m["selected_learned"], m["rival"]
    L = [f"# Results ({r['stage']})", "",
         f"Arms: {', '.join(r['arms'])}. Prompts: train {m['n']['train']}, val {m['n']['val']}, eval {m['n']['test']} "
         f"({r['near_duplicates_dropped']} near-duplicates removed). Quality source: {r['quality_source']}.", "",
         f"**Selected learned router (on validation): {pretty(sel)}. Pre-registered rival: {pretty(sb)}** (strongest basic on validation: {pretty(m.get('strongest_basic_on_val', sb))}).", "",
         "![curves](curves.png)", "", "## Router families (eval split)", "",
         "| family | AUC | 95% CI | gain vs no routing | gain vs rival | 95% CI | gap to oracle recovered |",
         "|---|---|---|---|---|---|---|"]
    for f, v in sorted(m["summary"].items(), key=lambda kv: -kv[1]["auc"]):
        L.append(f"| {pretty(f)}{' (not deployable)' if f == 'topic_gold' else ''} | {v['auc']:.4f} | {fmt_ci(v['auc_ci'])} | "
                 f"{v['gain_vs_no_routing']:+.4f} | {v['gain_vs_rival']:+.4f} | {fmt_ci(v['gain_vs_rival_ci'])} | "
                 f"{v['gap_recovered']:.1%} |")
    L += [f"| Oracle | {m['oracle_auc']:.4f} | | | | | 100% |", "", "## Matched-latency comparisons vs the rival", "",
          "| router | at latency of | quality | rival | diff | 95% CI | dz | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for k, v in m["matched_latency"].items():
        if v["family"] in (sel, "ensemble", "knn", "cascade", "topic_gold", "rules_keywords", "routellm_bert", "topic_archrouter"):
            L.append(f"| {pretty(v['family'])} | {v['target'].replace('at_latency_of_', '')} ({v['latency_s']:.1f}s) | {v['quality']:.3f} | "
                     f"{v['rival_quality']:.3f} | {v['diff']:+.3f} | {fmt_ci(v['diff_ci'])} | {v['cohens_dz']:.2f} | {v['p_holm']:.4f} |")
    lm = m["latency_to_match_best_single"]
    L += ["", f"Latency needed to match the best single arm (quality {lm['best_single_quality']:.3f} at {lm['best_single_latency_s']:.1f}s): "
          + ", ".join(f"{pretty(f)} {v['latency_s']:.1f}s ({v['saving']:.0%} saved)" for f, v in lm.items()
                      if isinstance(v, dict) and f in (sel, sb, "no_routing", "oracle", "cascade")), "",
          "## Per use case", "", "![per use case](per_use_case.png)", "", "## Modes", "", "![modes](modes.png)", "",
          "| mode | ours quality | ours latency | topic quality | topic latency | ours within budget | topic within budget |", "|---|---|---|---|---|---|---|"]
    for mode in r["modes"]["ours"]:
        o, b = r["modes"]["ours"][mode], r["modes"]["basic"][mode]
        wb = lambda x: f"{x['share_within_budget']:.0%}" if "share_within_budget" in x else ""
        L.append(f"| {mode} | {o['quality']:.3f} | {o['latency_mean_s']:.1f}s | {b['quality']:.3f} | {b['latency_mean_s']:.1f}s | {wb(o)} | {wb(b)} |")
    rg = r["regret"]
    L += ["", "## Regret at the balanced operating point", "",
          f"Ours: worse than always-largest on {rg['ours']['share_worse_than_largest']:.1%} of prompts, better on "
          f"{rg['ours']['share_better_than_largest']:.1%}; quality {rg['ours']['quality_delta_vs_largest']:+.3f} vs always-largest at "
          f"{rg['ours']['latency_saving_vs_largest']:.0%} less latency.", ""]
    if "repeated_splits" in r:
        L += ["## Robustness", "", "Repeated splits (gain vs rival): " + ", ".join(
            f"{x['gain_vs_basic']:+.4f}" for x in r["repeated_splits"] if x["gain_vs_basic"] is not None), "",
              f"Shuffled-label control: gain vs no routing {r['shuffled_control']['gain_vs_no_routing']:+.4f} "
              f"CI {fmt_ci(r['shuffled_control']['ci'])} (should include 0).", "",
              f"Latency-model ablation: AUC {r['ablation_latency_model']['auc_full']:.4f} with the prompt-aware length model vs "
              f"{r['ablation_latency_model']['auc_with_mean_latency']:.4f} with per-arm averages.", "",
              "![learning curve](learning_curve.png)", "", "![leave one use case out](louco.png)", ""]
    L += ["## Headroom (eval split)", "", "| use case | n | best single | oracle | oracle gain |", "|---|---|---|---|---|"]
    for uc, v in r["headroom_eval"].items():
        L.append(f"| {uc} | {v['n']} | {v['best_single']:.3f} | {v['oracle']:.3f} | {v['oracle_gain']:+.3f} |")
    (out / "results.md").write_text("\n".join(L), encoding="utf-8")


def main():
    out = Path(sys.argv[1])
    r = json.loads((out / "results.json").read_text())
    for fn in (fig_curves, fig_per_use_case, fig_modes, fig_learning, fig_louco):
        fn(r, out)
    write_md(r, out)
    print(f"wrote {out / 'results.md'}")


if __name__ == "__main__":
    main()
