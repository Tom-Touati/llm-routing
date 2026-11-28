"""Skill-profile routing, dev stage (exploratory; rival = trained topic routing).

Same evaluation protocol as scripts/repr_experiment.py: split seed 13, near-duplicate filter and topic
classifiers on the bge-small question embedding, eval = outer validation split; the test split is
never touched. The skill predictor sees only TRAIN questions' decompositions (runs/facets/decomp.jsonl).

Also writes the slide table: for each requirement type, each model's success rate on training
questions that demand it, and the per-arm logistic coefficients of the predicted skills.

  python scripts/skills_experiment.py [--quality-source auto_only] [--B 200]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.experiment import default_specs, run_comparison  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.routers.skills import SKILL_TYPES, SkillProfileRouter, load_decomp  # noqa: E402
from llm_router.splits import near_duplicates, split_assign  # noqa: E402

MAIN_ARMS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality-source", default="auto_only")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--decomp", default=str(ROOT / "runs" / "facets" / "decomp.jsonl"))
    a = ap.parse_args()
    t0 = time.time()
    decomp = load_decomp(a.decomp)
    pool = load_pool(arm_ids=MAIN_ARMS)
    data, _ = build_router_data(pool, MAIN_ARMS, quality_source=a.quality_source,
                                embedder=("BAAI/bge-small-en-v1.5", "fastembed"))
    q = data.emb
    split = split_assign(data.ids, [f"{u}|{s}" for u, s in zip(data.use_case, data.source)], seed=13)
    nd = ~near_duplicates(q, split, 0.95)
    tr_all = np.flatnonzero((split == "train") & nd)
    inner = split_assign(data.ids[tr_all], data.use_case[tr_all], seed=14, frac=(0.82, 0.18, 0.0))
    I = {"tr": tr_all[inner == "train"], "va": tr_all[inner == "val"], "te": np.flatnonzero((split == "val") & nd)}
    # Leakage rule: only training (and, for the refit, validation) questions' decompositions are visible.
    visible = set(data.ids[np.r_[I["tr"], I["va"]]])
    skills = {k: v for k, v in decomp.items() if k in visible}
    cover = np.mean([i in decomp for i in data.ids[I["tr"]]])
    print(f"decompositions: {len(decomp)} total; {cover:.0%} of train questions covered", flush=True)
    specs = [s for s in default_specs(None, fast=True, skills=skills)
             if s.family in ("no_routing", "topic_trained", "topic_gold", "knn", "skill_profile")]
    mk = lambda idx: replace(data.subset(idx), emb_q=q[idx])
    r = run_comparison(mk(I["tr"]), mk(I["va"]), mk(I["te"]), pool, specs, B=a.B, seed=0, ensemble=False)
    summ = {f: {"auc": v["auc"], "gain_vs_rival": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]}
            for f, v in r["summary"].items() if f != "cascade"}
    lm = {k: v for k, v in r["latency_to_match_best_single"].items() if isinstance(v, dict)}
    # Slide table from a skill_profile fitted on train only.
    sp = SkillProfileRouter(skills, C=1.0, use_topic=True).fit(data.subset(I["tr"]))
    out = {"n": {k: int(len(v)) for k, v in I.items()}, "quality_source": a.quality_source,
           "train_coverage": float(cover), "summary": summ, "latency_to_best": lm,
           "tuning": {f: t["selected"] for f, t in r["tuning"].items()},
           "skill_success": sp.skill_table_, "skill_coefficients": sp.coefficient_table(), "elapsed_s": time.time() - t0}
    dest = ROOT / "reports" / "skills"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "results.json").write_text(json.dumps(out, indent=1, default=float))
    L = ["# Skill-profile routing (dev, exploratory; rival = trained topic routing)", "",
         f"Prompts: train {out['n']['tr']}, val {out['n']['va']}, eval {out['n']['te']}; quality {a.quality_source}; "
         f"{cover:.0%} of train questions have a decomposition.", "",
         "| family | AUC | gain vs topic_trained | 95% CI |", "|---|---|---|---|"]
    for f, v in sorted(summ.items(), key=lambda kv: -kv[1]["auc"]):
        L.append(f"| {f} | {v['auc']:.4f} | {v['gain_vs_rival']:+.4f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] |")
    L += ["", "## Which model is good at which kind of requirement (train success rate)", "",
          "| requirement type | n | " + " | ".join(MAIN_ARMS) + " |", "|---|---|" + "---|" * len(MAIN_ARMS)]
    for t in SKILL_TYPES:
        row = sp.skill_table_.get(t)
        if row:
            best = max(MAIN_ARMS, key=lambda m: row[m])
            L.append(f"| {t} | {row['n']} | " + " | ".join(
                (f"**{row[m]:.2f}**" if m == best else f"{row[m]:.2f}") for m in MAIN_ARMS) + " |")
    (dest / "results.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {dest / 'results.md'} in {out['elapsed_s']:.0f}s")


if __name__ == "__main__":
    main()
