"""One summary of the held-out evidence, with significance marks, for the README and the deck.

  python scripts/summary_tables.py   -> reports/summary.md

Reads reports/ablations/results.json and the pre-registered reports/{scale_test,ood_test}/results.json.
p-values: from the bootstrap distribution where it was kept (ablations), otherwise from the reported 95% interval
under a normal approximation (p = 2(1 - Phi(|gain| / se)), se = interval width / 3.92). * p < 0.05, ** p < 0.01.
"""
from __future__ import annotations

import json
import math

from llm_router.io_utils import repo_path


def p_from_ci(est: float, lo: float, hi: float) -> float:
    se = (hi - lo) / 3.92
    return 1.0 if se <= 0 else math.erfc(abs(est) / se / math.sqrt(2))


def stars(p: float) -> str:
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def gain(est: float, ci: list, nd: int = 4) -> str:
    return f"{est:+.{nd}f}{stars(p_from_ci(est, *ci))} [{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def load(*parts):
    p = repo_path("reports", *parts)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    L = ["# Held-out evidence at a glance", "", "* p < 0.05, ** p < 0.01 (two-sided). Gains are path AUC differences unless stated.", ""]
    for what, title in (("scale_test", "Fresh test 3: new questions of known kinds (pre-registered, reports/prereg_scale.md)"),
                        ("ood_test", "Seven public datasets never used (pre-registered, reports/prereg_ood.md)")):
        r = load(what, "results.json")
        if r is None:
            reason = ("not run: the third-wave labels were lost with the reclaimed GPU box before this test finished"
                      if what == "scale_test" else "not run yet")
            L += [f"## {title}", "", reason, ""]
            continue
        L += [f"## {title}", "", f"train {r['n_train']:,} questions, test {r['n_test']:,}; decision: **{r['decision']}**", "",
              "| router | path AUC | vs topic routing | vs no routing |", "|---|---|---|---|"]
        vt, vn = r["comparisons"]["topic_trained"], r["comparisons"]["no_routing"]
        for f, v in vt.items():
            n = vn.get(f, {})
            L.append(f"| {f} | {v['auc']:.4f} | {gain(v['gain'], v['ci']) if f != 'topic_trained' else ''} | "
                     f"{gain(n['gain'], n['ci']) if n and f != 'no_routing' else ''} |")
        if r.get("learning_curve"):
            L += ["", "Learning curve (fine_resid_knn minus topic routing):", "", "| training data | questions | gain |", "|---|---|---|"]
            for k, v in r["learning_curve"].items():
                g = v.get("fine_resid_knn", {})
                L.append(f"| {k} | {v['n_train']:,} | {gain(g['gain'], g['ci']) if g else ''} |")
        L.append("")
    for folder, title in (("ablations", "the second-wave fresh test"), ("ablations_ood", "the seven never-used datasets")):
        a = load(folder, "results.json")
        if not a:
            continue
        L += [f"## Shipped system, ablations and baselines on {title} (reports/{folder}/results.md)", "",
              "| group | variant | path AUC | vs shipped |", "|---|---|---|---|"]
        for r in a["rows"]:
            d = "" if r["group"] == "shipped" else (f"{r['d_auc']:+.4f}{stars(r['d_auc_p'])} "
                                                    f"[{r['d_auc_ci'][0]:+.4f}, {r['d_auc_ci'][1]:+.4f}]")
            L.append(f"| {r['group']} | {'**' + r['name'] + '**' if r['group'] == 'shipped' else r['name']} | {r['auc']:.4f} | {d} |")
        L.append("")
    out = repo_path("reports", "summary.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
