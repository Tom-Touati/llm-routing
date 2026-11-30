"""Runner for the two later pre-registered tests:
  scale  reports/prereg_scale.md  (fresh test 3: third-wave fresh_test, chunks complete by 21:00 UTC)
  ood    reports/prereg_ood.md    (the 7 never-used datasets of data/reserve/reserve_ood.jsonl)

  python scripts/heldout_test.py scale [--B 2000]   -> reports/scale_test/
  python scripts/heldout_test.py ood   [--B 2000]   -> reports/ood_test/

Same machinery as scripts/fresh_test.py: inner validation split (seed 14, 18%) for tuning, refit on all training data,
path AUC, paired bootstrap stratified by use case (scale) or dataset (ood). Standard metrics and the three ratios
(at the operating point closest to the best single model's latency) are added for every family.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import fresh_test as FT
from llm_router.answer_space import AnswerStore, answer_embeddings, load_golden
from llm_router.arms import load_pool
from llm_router.eval import curves as C
from llm_router.eval.experiment import concat_data, default_specs, run_comparison
from llm_router.eval.ratios import default_tau, ratios
from llm_router.eval.standard import report as std_report
from llm_router.io_utils import read_jsonl
from llm_router.matrix import build_router_data
from llm_router.routers.residual import residual_specs
from llm_router.splits import split_assign

ROOT = Path(__file__).resolve().parents[1]

MAIN = FT.MAIN_ARMS
EMB = FT.EMB
CUTOFF = "06:00"  # prereg_scale amendment 2: wave relabelled (next day 06:00 UTC) after box B was lost
CUTOFF_NEXT_DAY = True


def guard(prereg: str):
    # On a server without git history: LLMR_PREREG_SHA256 = sha256 of `git show HEAD:<prereg>` (LF line endings),
    # taken on the workstation; the file here must hash to exactly that committed copy.
    pinned = os.environ.get("LLMR_PREREG_SHA256")
    if pinned:
        import hashlib
        got = hashlib.sha256((ROOT / prereg).read_text(encoding="utf-8").replace("\r\n", "\n").encode()).hexdigest()
        if got != pinned:
            sys.exit(f"{prereg} differs from the committed copy (LLMR_PREREG_SHA256)")
        return
    committed = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{prereg}"], capture_output=True, text=True).stdout
    if not committed or committed.replace("\r\n", "\n") != (ROOT / prereg).read_text(encoding="utf-8").replace("\r\n", "\n"):
        sys.exit(f"{prereg} must be committed and unchanged")


def wave3_ids():
    """Third-wave ids in chunks completed by every arm before 21:00 UTC (prereg_scale.md)."""
    log = (ROOT / "runs" / "logs" / "label_wave3.log").read_text(encoding="utf-8", errors="ignore").splitlines()
    def in_time(hhmm):
        return (hhmm <= CUTOFF) if not CUTOFF_NEXT_DAY else (hhmm >= "12:00" or hhmm <= "06:00")
    starts = [int(l.split()[1]) for l in log if l.startswith("CHUNK_DONE") and in_time(l.split()[2])]
    ids = [l.strip() for l in open(ROOT / "data" / "wave3_ids.txt") if l.strip()]
    return [i for s in starts for i in ids[s:s + 2000]], starts


def load_set(pool, bench, label_dir, ids=None):
    d, _ = build_router_data(pool, MAIN, bench=str(bench), label_dir=str(label_dir), quality_source="auto_only", embedder=EMB)
    if ids is not None:
        keep = set(ids)
        d = d.subset(np.flatnonzero([i in keep for i in d.ids]))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["scale", "ood"])
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--no-wave3", action="store_true", help="ood only: prereg_ood amendment 1 (third-wave labels lost)")
    a = ap.parse_args()
    if a.no_wave3 and a.what != "ood":
        sys.exit("--no-wave3 applies to the ood test only (reports/prereg_ood.md, amendment 1)")
    prereg = {"scale": "reports/prereg_scale.md", "ood": "reports/prereg_ood.md"}[a.what]
    guard(prereg)
    t0 = time.time()
    pool = load_pool(arm_ids=MAIN)
    d1, d2, s2 = FT.load_all(pool)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    if a.no_wave3:
        w3ids, chunks, d3, s3 = [], [], None, None
    else:
        w3ids, chunks = wave3_ids()
        d3 = load_set(pool, ROOT / "data" / "benchmark_more.jsonl", ROOT / "runs" / "labels_wave3", w3ids)
        s3 = np.array([split[i] for i in d3.ids])
    if a.what == "scale":
        if len(w3ids) < 4000:
            sys.exit(f"only {len(w3ids)} third-wave prompts complete by {CUTOFF}: the test is not run (prereg_scale.md)")
        train = concat_data(concat_data(d1, d2), d3.subset(np.flatnonzero(s3 == "train")))
        test = d3.subset(np.flatnonzero(s3 == "fresh_test"))
        strata_name = "use_case"
    else:
        train = concat_data(d1, d2) if a.no_wave3 else concat_data(concat_data(d1, d2), d3.subset(np.flatnonzero(s3 == "train")))
        test = load_set(pool, ROOT / "data" / "reserve" / "reserve_ood.jsonl", ROOT / "runs" / "labels_ood")
        strata_name = "source"
    keep = ~FT.near_dup_to(train.emb, test.emb)
    test = test.subset(np.flatnonzero(keep))
    print(f"{a.what}: wave-3 chunks {chunks}; train {len(train)}, test {len(test)} (dropped {int((~keep).sum())} near-duplicates)", flush=True)
    recs = {r["id"]: r for p in ("benchmark.jsonl", "benchmark_more.jsonl") for r in read_jsonl(ROOT / "data" / p)}
    E, m = answer_embeddings(list(train.ids), recs, golden=load_golden())
    AnswerStore.fill(train.ids, E, m)
    from fresh_test_qa import frozen_specs

    fam_qa, spec_qa, _, _ = frozen_specs()
    specs_all = {s.family: s for s in default_specs(None, fast=True) + residual_specs()}
    add = lambda d: replace(d, emb_q=d.emb, D=None)
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    tr, va = add(train.subset(np.flatnonzero(inner == "train"))), add(train.subset(np.flatnonzero(inner == "val")))
    tst = add(test)
    if strata_name == "source":                     # the bootstrap stratifies on use_case: use the dataset instead
        tst = replace(tst, use_case=np.asarray(tst.source))
    fams = ["no_routing", "topic_trained", "topic_trained_knnlen", "topic_trained_ridgelen", "fine_topic", "fine_resid_knn",
            "fine_resid_knn_ridgelen", "cluster"]
    specs = [specs_all[f] for f in fams] + [spec_qa]
    res = {"what": a.what, "n_train": len(train), "n_test": len(test), "wave3_chunks": chunks, "B": a.B, "comparisons": {}}
    for rival in ("topic_trained", "topic_trained_knnlen", "no_routing"):
        r = run_comparison(tr, va, tst, pool, specs, B=a.B, seed=0, ensemble=False, rival=rival)
        mm = r.get("main", r)
        res["comparisons"][rival] = {f: {"auc": v["auc"], "gain": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]}
                                     for f, v in mm["summary"].items() if f != "cascade"}
        print(rival, {f: round(v["gain"], 4) for f, v in res["comparisons"][rival].items()}, flush=True)
    p = res["comparisons"]["topic_trained"]["fine_resid_knn"]
    res["decision"] = ("transfers" if a.what == "ood" and p["ci"][0] > 0 else "hurts" if a.what == "ood" and p["ci"][1] < 0
                       else "beats topic routing" if p["ci"][0] > 0 else "not confirmed" if a.what == "scale" else "no detectable difference")
    # learning curve on fresh test 3 (scale only): wave 1, + wave 2, + wave-3 train
    if a.what == "scale":
        lc = {}
        for name, trn in (("wave 1", d1), ("+ wave 2", concat_data(d1, d2)), ("+ wave-3 train", train)):
            inn = split_assign(trn.ids, trn.use_case, seed=14, frac=(0.82, 0.18, 0.0))
            r = run_comparison(add(trn.subset(np.flatnonzero(inn == "train"))), add(trn.subset(np.flatnonzero(inn == "val"))), tst, pool,
                               [specs_all[f] for f in ("no_routing", "topic_trained", "fine_resid_knn", "fine_resid_knn_ridgelen")],
                               B=500, seed=0, ensemble=False, rival="topic_trained")
            mm = r.get("main", r)
            lc[name] = {"n_train": len(trn), **{f: {"gain": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]} for f, v in mm["summary"].items()}}
            print("learning curve", name, {f: round(v["gain"], 4) for f, v in lc[name].items() if isinstance(v, dict)}, flush=True)
        res["learning_curve"] = lc
    # standard metrics and ratios, every family refit on all training data
    from llm_router.eval.experiment import tune_family
    from llm_router.policy import predicted_latency

    preds = {}
    for s in specs:
        rt = tune_family(s, tr, va, pool).router.fit(add(train))
        pr = rt.predict(tst)
        preds[s.family] = (pr.q, predicted_latency(pool, tst.arm_ids, tst.prompt_tokens, pr.tokens))
    preds["oracle"] = (np.where(np.isfinite(tst.Q), tst.Q, 0), tst.L)
    params = [pool.models[pool.arm(x).model].params_b for x in tst.arm_ids]
    graders = {r["id"]: r["grader"] for p in ("benchmark_more.jsonl",) for r in read_jsonl(ROOT / "data" / p)}
    if a.what == "ood":
        graders.update({r["id"]: r["grader"] for r in read_jsonl(ROOT / "data" / "reserve" / "reserve_ood.jsonl")})
    tau = default_tau([graders.get(str(i), "exact_match") for i in tst.ids])
    res["standard"] = std_report(preds, tst.Q, tst.L, np.asarray(test.source), params, tau)
    singles = C.single_arm_policies(tst.Q, tst.L, tst.arm_ids)
    best_lat = singles.means()[0][res["standard"]["references"]["best"]]
    res["ratios"] = {}
    for f, (q, lat) in preds.items():
        if f == "oracle":
            continue
        ps = C.sweep_tradeoff(f, q, lat, tst.Q, tst.L)
        k = int(np.argmin(np.abs(ps.Lsel.mean(1) - best_lat)))
        ch = np.argmax(q - C.LAM_GRID[k] * lat - 1e-9 * lat, axis=1)
        res["ratios"][f] = {kk: v for kk, v in ratios(tst.Q, tst.L, ch, list(tst.arm_ids), params, tau, strata=np.asarray(test.use_case)).items()
                            if kk in ("quality_vs_heavy", "quality_vs_target", "latency_vs_target", "latency_vs_heavy")}
    if a.what == "ood":
        per = {}
        for s in np.unique(test.source):
            w = (np.asarray(test.source) == s).astype(float)
            per[s] = {f: float(C.path_area(*C.path_curve(C.sweep_tradeoff(f, q, lat, tst.Q, tst.L), w)[:2],
                                           *C.latency_range(singles))) for f, (q, lat) in preds.items()}
        res["per_dataset"] = per
    res["elapsed_s"] = time.time() - t0
    out = ROOT / "reports" / ("scale_test" if a.what == "scale" else "ood_test")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    L = [f"# {'Fresh test 3 (more training data)' if a.what == 'scale' else 'Out-of-distribution test (7 never-used datasets)'}", "",
         f"Pre-registered in {prereg}. Train {len(train)}, test {len(test)}, B={a.B}.", "",
         f"**Primary (fine_resid_knn vs topic_trained): {p['gain']:+.4f} [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}] -> {res['decision']}.**", "",
         "| family | vs topic_trained | vs topic + kNN lengths | vs no routing |", "|---|---|---|---|"]
    for f in res["comparisons"]["topic_trained"]:
        cells = [res["comparisons"][r].get(f) for r in ("topic_trained", "topic_trained_knnlen", "no_routing")]
        L.append(f"| {f} | " + " | ".join("" if c is None else f"{c['gain']:+.4f} [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}]" for c in cells) + " |")
    if "learning_curve" in res:
        L += ["", "Learning curve (gain vs topic_trained on fresh test 3):", ""]
        for k, v in res["learning_curve"].items():
            L.append(f"- {k} (n={v['n_train']}): fine_resid_knn {v['fine_resid_knn']['gain']:+.4f}, "
                     f"fine_resid_knn_ridgelen {v['fine_resid_knn_ridgelen']['gain']:+.4f}")
    L += ["", "| family | Gain@Best | CostSave | APGR | CPT(80%) | R1 vs heaviest | R2 vs cheapest satisfactory | R3 latency vs it |", "|---|---|---|---|---|---|---|---|"]
    for f, r in res["standard"].items():
        if not isinstance(r, dict) or "APGR" not in r:
            continue
        rr = res["ratios"].get(f)
        L.append(f"| {f} | {r['Gain@Best']:+.1%} | {r['CostSave']:.1%} | {r['APGR']:.3f} | {r['CPT(80%)']:.2f} | "
                 + (" | ".join(f"{rr[k]['value']:.3f}" for k in ("quality_vs_heavy", "quality_vs_target", "latency_vs_target")) if rr else " | | ") + " |")
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
