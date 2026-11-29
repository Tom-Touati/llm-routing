"""Fresh held-out test on the second labelling wave (protocol: reports/prereg_fresh.md).

Train = every first-wave auto-graded prompt + second-wave `train` prompts; test = second-wave
`fresh_test` prompts that are not near-duplicates of any training prompt. One primary comparison
(the pre-registered candidate vs topic_trained), everything else descriptive.

  python scripts/fresh_test.py --candidate <family> [--secondary f1 f2 ...] [--B 2000]
  python scripts/fresh_test.py --learning-curve   (descriptive: share of second-wave training data used)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.experiment import concat_data, default_specs, run_comparison  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402

MAIN_ARMS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]
EMB = ("BAAI/bge-small-en-v1.5", "fastembed")


def guard(candidate: str):
    decl = ROOT / "reports" / "prereg_fresh.md"
    log = subprocess.run(["git", "-C", str(ROOT), "log", "--format=%H", "--", "reports/prereg_fresh.md"],
                         capture_output=True, text=True).stdout.split()
    committed = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:reports/prereg_fresh.md"],
                               capture_output=True, text=True).stdout
    if not log or "CANDIDATE" in committed or f"`{candidate}`" not in committed:
        sys.exit("reports/prereg_fresh.md must be committed with the candidate named (as `family`) before the fresh test")
    if committed != decl.read_text(encoding="utf-8"):
        sys.exit("reports/prereg_fresh.md has uncommitted edits")


LABEL_DIR = str(ROOT / "runs" / "labels_more")


def load_all(pool):
    d1, _ = build_router_data(pool, MAIN_ARMS, quality_source="auto_only", embedder=EMB)
    d2, _ = build_router_data(pool, MAIN_ARMS, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=LABEL_DIR, quality_source="auto_only", embedder=EMB)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    s2 = np.array([split[i] for i in d2.ids])
    return d1, d2, s2


def near_dup_to(ref, X, thresh=0.95):
    drop = np.zeros(len(X), dtype=bool)
    for s in range(0, len(X), 1024):
        drop[s:s + 1024] = (X[s:s + 1024] @ ref.T).max(1) >= thresh
    return drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate")
    ap.add_argument("--secondary", nargs="*", default=[])
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--learning-curve", action="store_true")
    ap.add_argument("--label-dir", default=str(ROOT / "runs" / "labels_more"))
    ap.add_argument("--dry-run", action="store_true", help="skip the guard (plumbing check; writes nothing)")
    a = ap.parse_args()
    global LABEL_DIR
    LABEL_DIR = a.label_dir
    if not a.dry_run and not a.learning_curve:
        guard(a.candidate)
    t0 = time.time()
    pool = load_pool(arm_ids=MAIN_ARMS)
    d1, d2, s2 = load_all(pool)
    tr2 = np.flatnonzero(s2 == "train")
    te2 = np.flatnonzero(s2 == "fresh_test")
    print(f"wave 1: {len(d1)}; wave 2: {len(d2)} labelled ({len(tr2)} train, {len(te2)} fresh_test)", flush=True)
    try:
        from llm_router.routers.residual import residual_specs
        extra = residual_specs()
    except ImportError:
        extra = []
    specs_all = {s.family: s for s in default_specs(None, fast=True) + extra}
    fams = list(dict.fromkeys(["no_routing", "topic_trained", "topic_gold"] + ([a.candidate] if a.candidate else []) + a.secondary))
    specs = [specs_all[f] for f in fams]

    def evaluate(train, test, B, rival="topic_trained", fam_specs=None):
        inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
        tr, va = train.subset(np.flatnonzero(inner == "train")), train.subset(np.flatnonzero(inner == "val"))
        add = lambda d: replace(d, emb_q=d.emb, D=None)
        return run_comparison(add(tr), add(va), add(test), pool, fam_specs or specs, B=B, seed=0, ensemble=False, rival=rival)

    test = d2.subset(te2)
    if a.learning_curve:
        out = {}
        for frac in (0.0, 0.25, 0.5, 1.0):
            k = tr2[: int(round(frac * len(tr2)))] if frac > 0 else tr2[:0]
            train = concat_data(d1, d2.subset(k)) if len(k) else d1
            keep = ~near_dup_to(train.emb, test.emb)
            r = evaluate(train, test.subset(np.flatnonzero(keep)), B=200)
            m = r.get("main", r)
            out[frac] = {"n_train": len(train), "n_test": int(keep.sum()),
                         "summary": {f: {"gain_vs_rival": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]} for f, v in m["summary"].items()}}
            print(frac, len(train), {f: round(v["gain_vs_rival"], 4) for f, v in m["summary"].items()}, flush=True)
        dest = ROOT / "reports" / "fresh_test"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "learning_curve.json").write_text(json.dumps(out, indent=1, default=float))
        return
    train = concat_data(d1, d2.subset(tr2))
    keep = ~near_dup_to(train.emb, test.emb)
    test = test.subset(np.flatnonzero(keep))
    print(f"train {len(train)}, fresh test {len(test)} after dropping {int((~keep).sum())} near-duplicates", flush=True)
    r = evaluate(train, test, a.B)
    m = r.get("main", r)
    summ = {f: {"auc": v["auc"], "gain_vs_rival": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]}
            for f, v in m["summary"].items() if f != "cascade"}
    out = {"candidate": a.candidate, "n_train": len(train), "n_test": len(test), "B": a.B, "summary": summ,
           "per_use_case": m.get("per_use_case"), "latency_to_best": m.get("latency_to_match_best_single"),
           "tuning": {f: t["selected"] for f, t in m["tuning"].items()}, "elapsed_s": time.time() - t0}
    c = summ[a.candidate]
    out["decision"] = "beats topic routing" if c["ci"][0] > 0 else "not confirmed"
    # Amendment 1: key secondary vs the stronger fine_topic rival, and the near-template split.
    sec = {}
    if "fine_topic" in fams:
        rs = evaluate(train, test, a.B, rival="fine_topic", fam_specs=[specs_all[f] for f in ("no_routing", "fine_topic", a.candidate)])
        v = rs.get("main", rs)["summary"][a.candidate]
        sec["vs_fine_topic"] = {"gain": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]}
    nn = np.concatenate([(test.emb[s:s + 1024] @ train.emb.T).max(1) for s in range(0, len(test), 1024)])
    base = [specs_all[f] for f in ("no_routing", "topic_trained", a.candidate)]
    for name, m_ in (("nn_sim_ge_0.91", nn >= 0.91), ("nn_sim_lt_0.91", nn < 0.91)):
        rs = evaluate(train, test.subset(np.flatnonzero(m_)), a.B, fam_specs=base)
        v = rs.get("main", rs)["summary"][a.candidate]
        sec[name] = {"n": int(m_.sum()), "gain": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]}
    out["secondary"] = sec
    if a.dry_run:
        print(json.dumps({"summary": summ, "secondary": sec}, indent=1, default=float))
        return
    dest = ROOT / "reports" / "fresh_test"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "results.json").write_text(json.dumps(out, indent=1, default=float))
    L = [f"# Fresh held-out test (reports/prereg_fresh.md)", "",
         f"Train {len(train)} prompts (wave 1 + wave-2 train), fresh test {len(test)}; quality auto_only; B={a.B}.", "",
         f"**Primary: {a.candidate} vs topic_trained: {c['gain_vs_rival']:+.4f} AUC, 95% CI [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] "
         f"-> {out['decision']}.**", "", "Pre-declared secondaries (amendment 1):", ""]
    for k, v in sec.items():
        L.append(f"- {a.candidate} {k}: {v['gain']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]" + (f" (n={v['n']})" if "n" in v else ""))
    L += ["", "Same distribution as the first wave (same sources), new items: not a test of generalisation to new kinds of request.",
          "", "| family | AUC | gain vs topic_trained | 95% CI |", "|---|---|---|---|"]
    for f, v in sorted(summ.items(), key=lambda kv: -kv[1]["auc"]):
        L.append(f"| {f}{' (primary)' if f == a.candidate else ''} | {v['auc']:.4f} | {v['gain_vs_rival']:+.4f} | "
                 f"[{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] |")
    (dest / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
