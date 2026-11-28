"""Controlled representation comparison (dev stage; rival = trained topic routing).

Only what the learned routers *see* changes between conditions. The evaluation set (split and
near-duplicate filter) and the topic rival are always computed from the standard question
embedding (bge-small, RouterData.emb_q), so every condition is scored on the same prompts
against the same rival. (Running run_experiments.py with --embedder changes both, which is not
a fair comparison: mean-pooled LLM hidden states look alike, so the near-duplicate filter drops
far more prompts.)

Conditions:
  q        question embedding (bge-small)
  hidden   Qwen3-0.6B mean-pooled hidden state of the question ("model's-eye")
  concat   [q | hidden], each block unit-normalised

  python scripts/repr_experiment.py [--quality-source auto_only] [--B 200]

Test stage (exploratory secondary, pre-declared in reports/prereg_exploratory_hidden.md; run once,
on the research instance, by the session that owns the test run):
  python scripts/repr_experiment.py --stage test --conditions hidden --quality-source auto+judge --B 1000 --families knn
"""
from __future__ import annotations

import subprocess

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
from llm_router.matrix import _emb_cache_path, build_router_data  # noqa: E402
from llm_router.splits import near_duplicates, split_assign  # noqa: E402

MAIN_ARMS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]
FAMILIES = ["no_routing", "topic_trained", "topic_gold", "knn", "mf", "mlp", "logreg_emb"]


def unit(X):
    return (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def load_cache(name, backend, ids):
    z = np.load(_emb_cache_path(name, backend), allow_pickle=False)
    m = dict(zip(z["ids"].tolist(), z["emb"]))
    return np.stack([m[i] for i in ids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality-source", default="auto_only")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--families", nargs="*", default=FAMILIES)
    ap.add_argument("--stage", choices=["dev", "test"], default="dev")
    ap.add_argument("--conditions", nargs="*", default=["q", "hidden", "concat"])
    a = ap.parse_args()
    if a.stage == "test":
        decl = ROOT / "reports" / "prereg_exploratory_hidden.md"
        tracked = subprocess.run(["git", "-C", str(ROOT), "log", "--oneline", "--", str(decl.relative_to(ROOT))],
                                 capture_output=True, text=True).stdout.strip()
        if not decl.exists() or not tracked:
            sys.exit("reports/prereg_exploratory_hidden.md must be committed before the test stage")
    t0 = time.time()
    pool = load_pool(arm_ids=MAIN_ARMS)
    data, _ = build_router_data(pool, MAIN_ARMS, quality_source=a.quality_source,
                                embedder=("BAAI/bge-small-en-v1.5", "fastembed"))
    q = data.emb
    hid = unit(load_cache("qwen3-0.6b-hidden", "server", list(data.ids)))
    # Mean-pooled LLM states share a large common component; centre them on the TRAIN mean below.
    split = split_assign(data.ids, [f"{u}|{s}" for u, s in zip(data.use_case, data.source)], seed=13)
    nd = ~near_duplicates(q, split, 0.95)
    if a.stage == "test":  # same split as the primary test run (run_experiments --stage test)
        I = {k: np.flatnonzero((split == s) & nd) for k, s in (("tr", "train"), ("va", "val"), ("te", "test"))}
    else:  # dev: inner split of train; outer val plays the role of test (test split untouched)
        tr_all = np.flatnonzero((split == "train") & nd)
        inner = split_assign(data.ids[tr_all], data.use_case[tr_all], seed=14, frac=(0.82, 0.18, 0.0))
        I = {"tr": tr_all[inner == "train"], "va": tr_all[inner == "val"], "te": np.flatnonzero((split == "val") & nd)}
    hid_c = unit(hid - hid[I["tr"]].mean(0, keepdims=True))
    reps = {"q": q, "hidden": hid_c, "concat": unit(np.hstack([unit(q), hid_c]))}
    reps = {k: v for k, v in reps.items() if k in a.conditions}
    specs = [s for s in default_specs(None, fast=True) if s.family in set(a.families) | {"no_routing", "topic_trained"}]
    out = {"stage": a.stage, "n": {k: int(len(v)) for k, v in I.items()}, "quality_source": a.quality_source, "conditions": {}}
    for name, rep in reps.items():
        mk = lambda idx: replace(data.subset(idx), emb=rep[idx], emb_q=q[idx])
        r = run_comparison(mk(I["tr"]), mk(I["va"]), mk(I["te"]), pool, specs, B=a.B, seed=0, ensemble=False)
        m = r["main"] if "main" in r else r
        summ = {f: {"auc": v["auc"], "gain_vs_rival": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]}
                for f, v in m["summary"].items() if f != "cascade"}
        lm = {k: v for k, v in m["latency_to_match_best_single"].items() if isinstance(v, dict)}
        out["conditions"][name] = {"selected": m["selected_learned"], "summary": summ, "latency_to_best": lm}
        print(f"[{name}] selected={m['selected_learned']} " + " ".join(
            f"{f}={summ[f]['gain_vs_rival']:+.4f}" for f in ("knn", "mf", "mlp", "logreg_emb") if f in summ), flush=True)
    out["elapsed_s"] = time.time() - t0
    dest = ROOT / "reports" / ("representations" if a.stage == "dev" else "representations_test")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "results.json").write_text(json.dumps(out, indent=1, default=float))
    L = [f"# Representation comparison ({a.stage}; same eval set and topic rival in every condition)", "",
         f"Prompts: train {out['n']['tr']}, val {out['n']['va']}, eval {out['n']['te']}; quality {a.quality_source}.", "",
         "| representation | selected (val) | kNN | MF | MLP | logistic |", "|---|---|---|---|---|---|"]
    for c, s in out["conditions"].items():
        cell = lambda f: (f"{s['summary'][f]['gain_vs_rival']:+.4f} [{s['summary'][f]['ci'][0]:+.3f}, {s['summary'][f]['ci'][1]:+.3f}]"
                          if f in s["summary"] else "")
        L.append(f"| {c} | {s['selected']} | {cell('knn')} | {cell('mf')} | {cell('mlp')} | {cell('logreg_emb')} |")
    L += ["", "Cells: AUC gain vs trained topic routing (95% bootstrap CI)."]
    (dest / "results.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {dest / 'results.md'} in {out['elapsed_s']:.0f}s")


if __name__ == "__main__":
    main()
