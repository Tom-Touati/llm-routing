"""Quick evaluation of the yes/no self-assessment signals on the test questions only (no training needed for them).

  python scripts/yes_no_eval.py   -> reports/hidden_probe/yes_no_test.md

AUROC for "Qwen3-0.6B answers right" (score >= tau), overall and within dataset, on the second-wave fresh test and the
never-used datasets, with stratified bootstrap CIs; the hidden-state probe's P(right) (data/external/difficulty/
qwen3-0.6b-hidden.jsonl: on the never-used datasets trained on waves 1-2, on the fresh test cross-fitted on waves 1-2)
alongside. Near-duplicate filtering against training is not applied here (it is in scripts/hidden_probe.py).
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from llm_router.corpus import benchmark_records
from llm_router.eval.ratios import default_tau
from llm_router.io_utils import read_jsonl, repo_path

FIELDS = {"ik_06": "yes/no: 0.6B P(IK) 'can you answer?'", "simple_06": "yes/no: 0.6B 'simple request?'",
          "small_17": "yes/no: 1.7B 'could a 0.6B answer?'", "nli": "NLI zero-shot (deberta-v3-base)",
          "p_right": "hidden-state probe P(right) (trained)"}


def within(y, s, g):
    num = den = 0.0
    for k in np.unique(g):
        m = g == k
        if len(set(y[m])) == 2:
            num += m.sum() * roc_auc_score(y[m], s[m])
            den += m.sum()
    return num / den


def main():
    yn = {r["id"]: r for r in read_jsonl(repo_path("data", "external", "difficulty", "yes_no_test.jsonl"))}
    hp = {r["id"]: r for r in read_jsonl(repo_path("data", "external", "difficulty", "qwen3-0.6b-hidden.jsonl"))}
    recs = {**benchmark_records(), **{r["id"]: r for r in read_jsonl(repo_path("data", "reserve", "reserve_ood.jsonl"))}}
    split = json.loads(repo_path("data", "more_split.json").read_text())
    sets = {"fresh test": "labels_more", "never-used datasets": "labels_ood"}
    ood_ids = {r["id"] for r in read_jsonl(repo_path("data", "reserve", "reserve_ood.jsonl"))}
    L = ["# Yes/no self-assessment signals, test questions only", "",
         "One prefill, then P(Yes) / (P(Yes) + P(No)) at the assistant's first position (no generation). AUROC for "
         "\"Qwen3-0.6B answers right\"; 95% stratified bootstrap intervals. Zero-shot: nothing trained, except the "
         "hidden-state probe row (reference).", ""]
    rng = np.random.default_rng(0)
    for name, ldir in sets.items():
        lab = {r["prompt_id"]: r for r in read_jsonl(repo_path("runs", ldir, "qwen3-0.6b.jsonl"))}
        ids = [i for i in lab if i in yn and lab[i].get("score") is not None and
               ((name == "fresh test" and split.get(i) == "fresh_test") or (name != "fresh test" and i in ood_ids))]
        tau = np.asarray(default_tau([recs[i]["grader"] for i in ids]))
        y = np.array([lab[i]["score"] for i in ids], float) >= tau - 1e-9
        src = np.array([recs[i]["source"] for i in ids])
        L += [f"## {name} (n = {len(ids)}, 0.6B right on {y.mean():.0%})", "",
              "| signal | AUROC right | 95% CI | within-dataset AUROC | mean P(yes) | Yes+No mass |", "|---|---|---|---|---|---|"]
        boots = []
        for _ in range(300):
            boots.append(np.concatenate([rng.choice(np.flatnonzero(src == g), (src == g).sum()) for g in np.unique(src)]))
        for f, label in FIELDS.items():
            src_map = hp if f == "p_right" else yn
            s = np.array([src_map.get(i, {}).get(f, np.nan) for i in ids], float)
            ok = np.isfinite(s)
            if ok.sum() < 50:
                continue
            a = roc_auc_score(y[ok], s[ok])
            bs = [roc_auc_score(y[b][ok[b]], s[b][ok[b]]) for b in boots]
            mass = np.nanmean([yn.get(i, {}).get(f"yes_no_mass_{f}", np.nan) for i in ids]) if f in ("ik_06", "simple_06", "small_17") else np.nan
            L.append(f"| {label} | {a:.3f} | [{np.quantile(bs, .025):.3f}, {np.quantile(bs, .975):.3f}] | "
                     f"{within(y[ok], s[ok], src[ok]):.3f} | {np.nanmean(s):.2f} | {mass:.2f} |")
        L.append("")
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / "difficulty_models"))
    from common import PROBES
    L += ["## Probes", "", "| probe | " + " | ".join(FIELDS[f] for f in ("ik_06", "simple_06", "small_17", "nli")) + " |",
          "|---|---|---|---|---|"]
    for k, p in enumerate(PROBES):
        r = yn.get(f"probe:{k}", {})
        L.append(f"| {p} | " + " | ".join(f"{r.get(f, float('nan')):.2f}" for f in ("ik_06", "simple_06", "small_17", "nli")) + " |")
    out = repo_path("reports", "hidden_probe")
    out.mkdir(parents=True, exist_ok=True)
    (out / "yes_no_test.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
