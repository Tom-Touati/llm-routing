"""Run the evaluation campaign and write reports/<stage>/results.json (+ figures).

Stages:
  dev    train/val only: the test split is never touched. Inner split of train gives a dev
         validation set; the outer val split plays the role of test. Used to choose the pool,
         features and router families before pre-registration.
  test   requires reports/prereg.md to exist and be committed in git. Runs the full evidence
         ladder on the locked test split.

  python scripts/run_experiments.py --stage dev [--arms a b c] [--quick]
  python scripts/run_experiments.py --stage test
  python scripts/run_experiments.py --synthetic --stage dev --quick      # pipeline smoke test
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval import curves as C  # noqa: E402
from llm_router.eval.experiment import concat_data, default_specs, run_comparison  # noqa: E402
from llm_router.eval.stats import ci  # noqa: E402
from llm_router.modes_fit import evaluate_modes, fit_modes  # noqa: E402
from llm_router.policy import ModeConfig, decide, predicted_latency  # noqa: E402
from llm_router.splits import leave_one_group_out, near_duplicates, split_assign  # noqa: E402


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def centroids_for(pool, use_cases_cfg=ROOT / "configs" / "use_cases.yaml", synthetic_data=None):
    if synthetic_data is not None:
        return {uc: synthetic_data.emb[synthetic_data.use_case == uc][:5].mean(0) for uc in np.unique(synthetic_data.use_case)}
    from llm_router.features import get_embedder
    from llm_router.io_utils import load_yaml

    cfg = load_yaml(use_cases_cfg)
    emb = get_embedder(pool.embedder["name"], pool.embedder["backend"])
    out = {}
    for uc, spec in cfg["use_cases"].items():
        v = emb.encode(spec["exemplars"]).mean(0)
        out[uc] = v / np.linalg.norm(v)
    return out


def headroom(data) -> dict:
    """Per use case: each arm's mean quality, best single arm, oracle (per-prompt best) quality."""
    out = {}
    for uc in list(np.unique(data.use_case)) + ["ALL"]:
        m = np.ones(len(data), bool) if uc == "ALL" else data.use_case == uc
        Q = np.nan_to_num(data.Q[m])
        arm_q = {a: float(Q[:, i].mean()) for i, a in enumerate(data.arm_ids)}
        arm_l = {a: float(data.L[m][:, i].mean()) for i, a in enumerate(data.arm_ids)}
        best = max(arm_q.values())
        out[str(uc)] = {"n": int(m.sum()), "arm_quality": arm_q, "arm_latency_s": arm_l, "best_single": best,
                        "oracle": float(Q.max(1).mean()), "oracle_gain": float(Q.max(1).mean() - best)}
    return out


def complementarity(data) -> dict:
    """Pairwise: share of prompts where arm a is right and arm b wrong (helps choose the pool)."""
    Q = np.nan_to_num(data.Q) >= 0.5
    out = {}
    for i, a in enumerate(data.arm_ids):
        for j, b in enumerate(data.arm_ids):
            if i != j:
                out[f"{a}>{b}"] = float((Q[:, i] & ~Q[:, j]).mean())
    return out


def deep_mode_eval(router_cfg, basic_cfg, data, split, keep, stage, modes, quality_source, embedder) -> dict:
    """All four modes on the thinking subset (every arm, incl. thinking), reusing the main split
    assignment by prompt id. Reports correctness, judged depth (where available) and latency."""
    from llm_router.matrix import build_router_data
    from llm_router.policy import ModeConfig as MC

    pool6 = load_pool()
    d6, _ = build_router_data(pool6, pool6.arm_ids, quality_source=quality_source, embedder=embedder, judge_id=os.environ.get("LLMR_JUDGE_ID", "gpt-oss-20b"))
    split_of = {i: s for i, s, k in zip(data.ids, split, keep) if k}
    s6 = np.array([split_of.get(i, "none") for i in d6.ids])
    if stage == "dev":
        tr_m, ev_m = s6 == "train", s6 == "val"
    else:
        tr_m, ev_m = np.isin(s6, ["train", "val"]), s6 == "test"
    tr6, ev6 = d6.subset(np.flatnonzero(tr_m)), d6.subset(np.flatnonzero(ev_m))
    out = {"n_train": len(tr6), "n_eval": len(ev6), "arms": d6.arm_ids,
           "depth_labels": bool(d6.D is not None and np.isfinite(d6.D).any())}
    m4 = {k: MC(**v.to_dict()) for k, v in modes.items()}
    for name, cfg in (("ours", router_cfg), ("rival", basic_cfg)):
        r = cfg.clone().fit(tr6)
        out[name] = evaluate_modes(r, ev6, pool6, m4)
    # reference points: always-4B (no thinking) and always-4B-thinking
    for a in d6.arm_ids:
        i = d6.arm_ids.index(a)
        out.setdefault("single_arms", {})[a] = {
            "quality": float(np.nanmean(ev6.Q[:, i])), "latency_mean_s": float(np.mean(ev6.L[:, i])),
            "depth": None if ev6.D is None else float(np.nanmean(ev6.D[:, i]))}
    return out


def regret_and_flip(router, test, pool, mode: ModeConfig, largest_idx: int) -> dict:
    pred = router.predict(test)
    lat = predicted_latency(pool, test.arm_ids, test.prompt_tokens, pred.tokens)
    ch = decide(mode, pred, lat)
    r = np.arange(len(ch))
    q = np.nan_to_num(test.Q[r, ch])
    q_large = np.nan_to_num(test.Q[:, largest_idx])
    q_best = np.nan_to_num(test.Q).max(1)
    return {"share_worse_than_largest": float((q < q_large - 1e-9).mean()),
            "share_better_than_largest": float((q > q_large + 1e-9).mean()),
            "mean_regret_vs_oracle": float((q_best - q).mean()),
            "latency_saving_vs_largest": float(1 - test.L[r, ch].mean() / test.L[:, largest_idx].mean()),
            "quality_delta_vs_largest": float(q.mean() - q_large.mean())}


def run(stage: str, arms=None, quick=False, synthetic=False, B=1000, out_dir=None, quality_source="auto+judge",
        seeds=(13, 21, 34, 55, 89), embedder=None, families=None, tag: str = ""):
    t_start = time.time()
    if synthetic:
        from llm_router.synthetic import make_synthetic

        data, pool = make_synthetic(n=3000, seed=0)
        cents = centroids_for(pool, synthetic_data=data)
    else:
        from llm_router.matrix import build_router_data

        pool = load_pool(arm_ids=arms)
        if embedder:
            pool.embedder = {"name": embedder[0], "backend": embedder[1]}
        # Main comparison: the arms labelled on every prompt (thinking arms are on a subset only).
        arms = arms or [a.id for a in pool.arms if not a.deep_capable]
        data, _ = build_router_data(pool, arms, quality_source=quality_source, embedder=embedder, judge_id=os.environ.get("LLMR_JUDGE_ID", "gpt-oss-20b"))
        try:
            cents = centroids_for(pool)
        except Exception as e:  # e.g. a server-backed embedder that is not reachable from here
            print(f"zero-shot topic centroids unavailable ({type(e).__name__}); topic_zeroshot skipped", flush=True)
            cents = None
    B = 200 if quick else B
    external = {}
    if not synthetic:
        from llm_router.routers import TopicRouter
        from llm_router.routers.external import RouteLLMBertRouter, load_scores

        p = ROOT / "data" / "external" / "routellm_bert.jsonl"
        if p.exists():
            sc = load_scores(p, "strong_win")
            external["routellm_bert"] = lambda sc=sc: RouteLLMBertRouter(sc)
        p = ROOT / "data" / "external" / "arch_router.jsonl"
        if p.exists():
            labels = load_scores(p, "route")
            external["topic_archrouter"] = lambda labels=labels: TopicRouter("external", external=labels, smoothing=5.0,
                                                                              name="topic[arch-router]")
    skills = None
    if not synthetic and (ROOT / "runs" / "facets" / "decomp.jsonl").exists():
        from llm_router.routers.skills import load_decomp

        skills = load_decomp(ROOT / "runs" / "facets" / "decomp.jsonl")
    specs = default_specs(cents, fast=quick, external=external, skills=skills)
    if families:
        specs = [x for x in specs if x.family in families]
    split = split_assign(data.ids, [f"{u}|{s}" for u, s in zip(data.use_case, data.source)], seed=seeds[0])
    dup = near_duplicates(data.emb, split, 0.95)
    keep = ~dup
    res = {"stage": stage, "n_total": len(data), "near_duplicates_dropped": int(dup.sum()),
           "arms": data.arm_ids, "quality_source": quality_source}
    idx = {s: np.flatnonzero((split == s) & keep) for s in ("train", "val", "test")}

    if stage == "dev":
        # Inner split of train for tuning; outer val acts as the evaluation set.
        inner = split_assign(data.ids[idx["train"]], data.use_case[idx["train"]], seed=seeds[0] + 1, frac=(0.82, 0.18, 0.0))
        tr = data.subset(idx["train"][inner == "train"])
        va = data.subset(idx["train"][inner == "val"])
        te = data.subset(idx["val"])
    else:
        prereg = ROOT / "reports" / "prereg.md"
        if not synthetic:
            if not prereg.exists():
                sys.exit("reports/prereg.md missing: pre-register before opening the test split")
            tracked = subprocess.run(["git", "-C", str(ROOT), "log", "--oneline", "--", "reports/prereg.md"],
                                     capture_output=True, text=True).stdout.strip()
            if not tracked:
                sys.exit("reports/prereg.md is not committed")
            res["prereg_commit"] = tracked.splitlines()[0]
        tr, va, te = data.subset(idx["train"]), data.subset(idx["val"]), data.subset(idx["test"])

    res["headroom_eval"] = headroom(te)
    res["headroom_train"] = headroom(tr)
    res["complementarity"] = complementarity(concat_data(tr, va))

    # 1-3. main comparison with bootstrap, matched latency and per-use-case verdicts
    print("main comparison…", flush=True)
    main = run_comparison(tr, va, te, pool, specs, B=B, seed=seeds[0])
    tuned = {t.family: t for t in main.pop("_tuned")}
    res["main"] = main
    sel = main["selected_learned"]
    sb = main["rival"]
    print(f"  selected={sel} strongest_basic={sb} "
          f"gain={main['summary'][sel]['gain_vs_rival']:.4f} ci={main['summary'][sel]['gain_vs_rival_ci']}", flush=True)

    # Save the selected configurations (fitted on train+val) for packaging and extra validation.
    if not synthetic:
        cand = ROOT / "artifacts" / "candidates" / (stage + (f"_{tag}" if tag else ""))  # tagged runs never overwrite main candidates
        cand.mkdir(parents=True, exist_ok=True)
        tuned[sel].router.save(cand / "ours.pkl")
        tuned[sb].router.save(cand / "basic.pkl")
        (cand / "selection.json").write_text(json.dumps({"ours": sel, "ours_config": tuned[sel].router.name,
                                                         "basic": sb, "basic_config": tuned[sb].router.name,
                                                         "arms": data.arm_ids, "split_seed": seeds[0]}, indent=1))

    # modes (fitted on val with a train-only router; evaluated on the eval split)
    router_tr = tuned[sel].router.clone().fit(tr)
    modes, info = fit_modes(router_tr, va, pool)
    router_full = tuned[sel].router  # already refit on train+val
    basic_full = tuned[sb].router
    res["modes"] = {"ours": evaluate_modes(router_full, te, pool, modes),
                    "basic": evaluate_modes(basic_full, te, pool, modes), "fit_info": info}
    sizes = [pool.models[pool.arm(a).model].params_b if not pool.arm(a).deep_capable else -1 for a in te.arm_ids]
    largest = int(np.argmax(sizes))
    res["regret"] = {"ours": regret_and_flip(router_full, te, pool, modes["balanced"], largest),
                     "basic": regret_and_flip(basic_full, te, pool, modes["balanced"], largest)}

    # deep mode: evaluated on the thinking-arm subset, which carries every arm incl. thinking.
    if not synthetic and any(a.deep_capable for a in load_pool().arms):
        try:
            res["deep_mode"] = deep_mode_eval(tuned[sel].router, tuned[sb].router, data, split, keep, stage, modes,
                                             quality_source, embedder)
        except Exception as e:  # labels/judgements for the subset may be incomplete in early dev runs
            res["deep_mode"] = {"error": repr(e)[:300]}

    if quick and stage == "dev":
        res["elapsed_s"] = time.time() - t_start
        return res, pool

    # 4. repeated splits (different seeds) — selected family vs strongest basic family
    print("repeated splits…", flush=True)
    rep = []
    pool_all = data.subset(np.flatnonzero(keep & ((split != "test") if stage == "dev" else np.ones(len(data), bool))))
    for s in seeds[1:]:
        sp = split_assign(pool_all.ids, pool_all.use_case, seed=s)
        r = run_comparison(pool_all.subset(np.flatnonzero(sp == "train")), pool_all.subset(np.flatnonzero(sp == "val")),
                           pool_all.subset(np.flatnonzero(sp == "test")), pool,
                           [x for x in specs if x.family in (sel, sb, "no_routing")], B=100, seed=s, ensemble=False)
        rep.append({"seed": s, "gain_vs_basic": r["summary"][sel]["gain_vs_rival"] if sel in r["summary"] else None,
                    "gain_vs_no_routing": r["summary"].get(sel, {}).get("gain_vs_no_routing")})
    res["repeated_splits"] = rep

    # 5. leave-one-use-case-out (generalisation to an unseen tool)
    print("leave-one-use-case-out…", flush=True)
    lo = []
    for g, tr_idx, te_idx in leave_one_group_out(pool_all.use_case):
        rest = pool_all.subset(tr_idx)
        sp = split_assign(rest.ids, rest.use_case, seed=seeds[0], frac=(0.85, 0.15, 0.0))
        r = run_comparison(rest.subset(np.flatnonzero(sp == "train")), rest.subset(np.flatnonzero(sp == "val")),
                           pool_all.subset(te_idx), pool,
                           [x for x in specs if x.family in (sel, "no_routing", "rules_length", "rules_keywords", "topic_zeroshot", "topic_trained")],
                           B=200, seed=0, ensemble=False)
        s = r["summary"]
        lo.append({"held_out": str(g), "n": int(len(te_idx)), "rival": r["rival"],
                   "gain_vs_no_routing": s[sel]["gain_vs_no_routing"], "gain_vs_no_routing_ci": s[sel]["gain_vs_no_routing_ci"],
                   "gain_vs_rival": s[sel]["gain_vs_rival"], "gain_vs_rival_ci": s[sel]["gain_vs_rival_ci"]})
    res["leave_one_use_case_out"] = lo

    # 6. learning curve
    print("learning curve…", flush=True)
    lc = []
    rng = np.random.default_rng(0)
    for frac in (0.1, 0.25, 0.5, 1.0):
        sub = np.sort(rng.choice(len(tr), max(50, int(frac * len(tr))), replace=False))
        r = run_comparison(tr.subset(sub), va, te, pool, [x for x in specs if x.family in (sel, sb, "no_routing", "knn", "logreg_emb")],
                           B=100, seed=0, ensemble=False)
        lc.append({"frac": frac, "n_train": int(len(sub)), **{f: r["summary"][f]["auc"] for f in r["summary"]}})
    res["learning_curve"] = lc

    # 7. shuffled-label control
    print("shuffled-label control…", flush=True)
    perm = np.random.default_rng(1).permutation(len(tr))
    tr_sh = tr.subset(np.arange(len(tr)))
    tr_sh.Q, tr_sh.T, tr_sh.L = tr.Q[perm], tr.T[perm], tr.L[perm]
    if tr.D is not None:
        tr_sh.D = tr.D[perm]
    r = run_comparison(tr_sh, va, te, pool, [x for x in specs if x.family in (sel, "no_routing")], B=200, seed=0,
                       ensemble=False, refit_on_trainval=False)
    res["shuffled_control"] = {"gain_vs_no_routing": r["summary"][sel]["gain_vs_no_routing"],
                               "ci": r["summary"][sel]["gain_vs_no_routing_ci"]}

    # 8. latency-model ablation: our quality predictor with the basic (per-arm mean) latency model
    from llm_router.routers import TokenModel

    abl = tuned[sel].router.clone()
    abl.token_model = TokenModel("mean")
    abl.fit(concat_data(tr, va))
    abl.name = f"{sel}+mean_latency"
    singles = C.single_arm_policies(te.Q, te.L, te.arm_ids)
    from llm_router.eval.experiment import router_policies

    ps, _, _ = router_policies(abl, te, pool)
    lat, q = ps.concat(singles).means()
    x, y, _ = C.envelope(lat, q)
    lo_, hi_ = C.latency_range(singles)
    res["ablation_latency_model"] = {"auc_with_mean_latency": C.area(x, y, lo_, hi_), "auc_full": main["summary"][sel]["auc"]}
    res["elapsed_s"] = time.time() - t_start
    return res, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test"], required=True)
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--quality-source", default="auto+judge", choices=["auto+judge", "auto_only", "judge_only"])
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--embedder", nargs=2, metavar=("NAME", "BACKEND"))
    ap.add_argument("--families", nargs="*")
    a = ap.parse_args()
    res, _ = run(a.stage, a.arms, a.quick, a.synthetic, a.B, quality_source=a.quality_source,
                 embedder=tuple(a.embedder) if a.embedder else None, families=a.families, tag=a.tag)
    name = a.stage + ("_synthetic" if a.synthetic else "") + (f"_{a.tag}" if a.tag else "")
    out = ROOT / "reports" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(jsonable(res), indent=1))
    print(f"wrote {out / 'results.json'} in {res['elapsed_s']:.0f}s")


if __name__ == "__main__":
    main()
