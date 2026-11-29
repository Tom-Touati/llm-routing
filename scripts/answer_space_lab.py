"""Development CV for the answer-space + density router (reports/prereg_answer_space.md).

Same prompts, folds, tuning and scoring as scripts/cv_lab.py (first wave, auto-graded only,
5-fold grouped by near-duplicate). Writes reports/cv/<tag>/ like cv_lab, plus the answer coverage.

  python scripts/answer_space_lab.py --tag qa_dev                    # all 12 sub-families + rivals
  python scripts/answer_space_lab.py --families qa_resid_aw0.5_dens   # a subset
  python scripts/answer_space_lab.py --freeze                         # write reports/answer_space/frozen.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cv_lab  # noqa: E402
from llm_router.answer_space import AnswerStore, answer_embeddings, load_golden  # noqa: E402
from llm_router.eval.experiment import default_specs  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.routers.answer_space import answer_space_specs  # noqa: E402
from llm_router.routers.residual import residual_specs  # noqa: E402
from llm_router.routers.additive_space import additive_specs  # noqa: E402
from llm_router.routers.profile_space import profile_specs  # noqa: E402

RIVALS = ["no_routing", "topic_trained", "fine_topic", "fine_resid_knn"]


def fill_answers(ids, bench_paths=("data/benchmark.jsonl",)):
    recs = {}
    for p in bench_paths:
        for r in read_jsonl(ROOT / p):
            recs[r["id"]] = r
    golden = load_golden()
    E, mask = answer_embeddings(list(ids), recs, golden=golden)
    AnswerStore.fill(ids, E, mask)
    cov = Counter()
    tot = Counter()
    for i, m in zip(ids, mask):
        s = recs[i]["source"]
        tot[s] += 1
        cov[s] += int(m)
    return {s: f"{cov[s]}/{tot[s]}" for s in sorted(tot)}, float(mask.mean()), len(golden)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--tag", default="qa_dev")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--embedder", nargs=2, help="NAME BACKEND for what learned routers see (topic rival stays bge-small)")
    ap.add_argument("--freeze", action="store_true", help="pick the best qa_* family from reports/cv/<tag> and freeze it")
    a = ap.parse_args()
    if a.freeze:
        return freeze(a.tag)
    t0 = time.time()
    pool, data = cv_lab.load("auto_only", a.embedder)
    coverage, share, n_golden = fill_answers(data.ids)
    print(f"answers: {share:.0%} of prompts ({n_golden} verified golden answers); per source {coverage}", flush=True)
    groups = cv_lab.dup_groups(data.emb_q)
    folds = cv_lab.make_folds(data.ids, np.array([f"{u}|{s}" for u, s in zip(data.use_case, data.source)]), groups, a.folds)
    print(f"{len(data)} prompts, folds {np.bincount(folds).tolist()}", flush=True)
    specs = {s.family: s for s in default_specs(None, fast=True) + residual_specs() + answer_space_specs() + additive_specs() + profile_specs()}
    fams = list(dict.fromkeys(RIVALS + (a.families or [s.family for s in answer_space_specs()])))
    oof, picked = cv_lab.run_cv(pool, data, [specs[f] for f in fams], folds, a.folds, log=lambda m: print(m, flush=True))
    ns = SimpleNamespace(tag=a.tag, folds=a.folds, B=a.B, train_frac=1.0, quality_source="auto_only", analysis=False)
    cv_lab.finish(ns, data, folds, oof, picked, fams, t0)
    dest = ROOT / "reports" / "cv" / a.tag
    (dest / "answers.json").write_text(json.dumps({"share": share, "n_golden": n_golden, "per_source": coverage}, indent=1))


def freeze(tag: str):
    """Best qa_* family by CV gain over topic_trained. `tag` may list several runs ("a,b"): a later run overrides
    an earlier one for the same family (e.g. answer-space variants re-run once golden answers exist)."""
    qa, picked, sources = {}, {}, {}
    for t in tag.split(","):
        res = json.loads((ROOT / "reports" / "cv" / t / "results.json").read_text())
        for f, v in res["summary"].items():
            if f.startswith("qa_"):
                qa[f], picked[f], sources[f] = v, res["picked"][f], t
    best = max(qa, key=lambda f: qa[f]["gain_vs_rival"])
    out = ROOT / "reports" / "answer_space" / "frozen.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"family": best, "cv_tags": tag, "cv_source_of_best": sources[best],
                               "cv_gain_vs_topic_trained": qa[best]["gain_vs_rival"], "cv_ci": qa[best]["ci"],
                               "configs_picked_per_fold": picked[best], "n_families_compared": len(qa),
                               "all_families": {f: {"gain": v["gain_vs_rival"], "run": sources[f]} for f, v in qa.items()}}, indent=1))
    print(f"frozen {best}: CV gain {qa[best]['gain_vs_rival']:+.4f} {qa[best]['ci']}")


if __name__ == "__main__":
    main()
