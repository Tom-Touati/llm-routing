"""Fresh test of the answer-space + density router (reports/prereg_answer_space.md).

Same data, split, near-duplicate filter, training set and tuning as scripts/fresh_test.py (imported from it).

  python scripts/fresh_test_qa.py                 # primary + key secondaries + H1-H3 + modes (+ best-of-3 triples)
  python scripts/fresh_test_qa.py --extras        # also few-shot, best-of-3 and 7-arm analyses (needs their labels)
Writes reports/answer_space/fresh/{results.json,results.md,decisions.jsonl,best3_triples.jsonl}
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fresh_test as FT  # noqa: E402
from llm_router.answer_space import AnswerStore, answer_embeddings, load_golden  # noqa: E402
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.experiment import RouterSpec, concat_data, default_specs, run_comparison, tune_family  # noqa: E402
from llm_router.io_utils import read_jsonl, write_jsonl  # noqa: E402
from llm_router.modes_density import decide_density, fit_modes, realised  # noqa: E402
from llm_router.policy import predicted_latency  # noqa: E402
from llm_router.routers.answer_space import QADensityRouter, answer_space_specs  # noqa: E402
from llm_router.routers.residual import residual_specs  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402

OUT = ROOT / "reports" / "answer_space" / "fresh"
LARGE = ("qwen3-4b", "granite-4.2-3b")


def guard():
    # On a server without the git history: LLMR_GUARD_SHA256="<sha of prereg>,<sha of frozen.json>", taken on the
    # workstation from `git show HEAD:<file> | sha256sum`; the files here must hash to exactly those committed copies.
    pinned = os.environ.get("LLMR_GUARD_SHA256")
    if pinned:
        import hashlib
        files = ("reports/prereg_answer_space.md", "reports/answer_space/frozen.json")
        got = [hashlib.sha256((ROOT / f).read_text(encoding="utf-8").replace("\r\n", "\n").encode()).hexdigest() for f in files]
        if got != pinned.split(","):
            sys.exit("files differ from the committed copies (LLMR_GUARD_SHA256)")
        return
    for f in ("reports/prereg_answer_space.md", "reports/answer_space/frozen.json"):
        committed = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{f}"], capture_output=True, text=True).stdout
        if not committed:
            sys.exit(f"{f} must be committed before the fresh test")
        if committed.replace("\r\n", "\n") != (ROOT / f).read_text(encoding="utf-8").replace("\r\n", "\n"):
            sys.exit(f"{f} has uncommitted edits")


def boot_ci(x, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    s = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))]


def diff_ci(a, b, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(B)]
    return [float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))]


def frozen_specs(family: str | None = None):
    fz = {"family": family} if family else json.loads((ROOT / "reports" / "answer_space" / "frozen.json").read_text())
    fam = fz["family"]
    allspecs = {s.family: s for s in answer_space_specs()}
    t, aw, dens = fam.split("_")[1], float(fam.split("_aw")[1].split("_")[0]), fam.endswith("_dens")
    mk = lambda **kw: [(lambda p=p, w=w: QADensityRouter(**{**dict(target=t, aw=aw, dens=dens, penalty=p, width=w), **kw}))
                       for p in (kw.pop("_pens", (0.0, 0.5, 1.0))) for w in (64, 256)]
    abl = [RouterSpec(f"{fam}__no_answer_space", False, mk(aw=0.0)) if aw > 0 else None,
           RouterSpec(f"{fam}__no_density", False, mk(dens=False)) if dens else None,
           RouterSpec(f"{fam}__no_penalty", False, mk(_pens=(0.0,)))]
    return fam, allspecs[fam], [s for s in abl if s is not None], fz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--extras", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="plumbing check: no guard, needs --label-dir and --family")
    ap.add_argument("--label-dir")
    ap.add_argument("--family")
    a = ap.parse_args()
    if not a.dry_run:
        guard()
    else:
        global OUT
        OUT = Path(a.label_dir) / "_out"
    if a.label_dir:
        FT.LABEL_DIR = a.label_dir
    t0 = time.time()
    pool = load_pool(arm_ids=FT.MAIN_ARMS)
    d1, d2, s2 = FT.load_all(pool)
    tr2, te2 = np.flatnonzero(s2 == "train"), np.flatnonzero(s2 == "fresh_test")
    train = concat_data(d1, d2.subset(tr2))
    test = d2.subset(te2)
    keep = ~FT.near_dup_to(train.emb, test.emb)
    test = test.subset(np.flatnonzero(keep))
    # Answers for TRAINING questions only (nothing about a fresh_test prompt's answer is ever loaded).
    recs = {r["id"]: r for p in ("benchmark.jsonl", "benchmark_more.jsonl") for r in read_jsonl(ROOT / "data" / p)}
    E, m = answer_embeddings(list(train.ids), recs, golden=load_golden())
    AnswerStore.fill(train.ids, E, m)
    fam, spec, ablations, fz = frozen_specs(a.family if a.dry_run else None)
    print(f"train {len(train)} ({m.mean():.0%} with answers), fresh test {len(test)}; candidate {fam}", flush=True)
    specs_all = {s.family: s for s in default_specs(None, fast=True) + residual_specs()}
    add = lambda d: replace(d, emb_q=d.emb, D=None)
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    tr, va = add(train.subset(np.flatnonzero(inner == "train"))), add(train.subset(np.flatnonzero(inner == "val")))
    tst, trn = add(test), add(train)

    def comp(rival, fams_specs):
        r = run_comparison(tr, va, tst, pool, fams_specs, B=a.B, seed=0, ensemble=False, rival=rival)
        mm = r.get("main", r)
        return {f: {"auc": v["auc"], "gain": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]} for f, v in mm["summary"].items()
                if f != "cascade"}, mm

    res = {"candidate": fam, "frozen": fz, "n_train": len(train), "n_test": len(test), "B": a.B}
    S = lambda *f: [specs_all[x] for x in f]
    prim, mm = comp("topic_trained", S("no_routing", "topic_trained", "fine_topic", "fine_resid_knn") + [spec] + ablations)
    res["primary"] = prim
    res["decision"] = "beats topic routing" if prim[fam]["ci"][0] > 0 else "not confirmed"
    res["per_use_case"] = mm.get("per_use_case")
    res["vs_fine_topic"] = comp("fine_topic", S("no_routing", "fine_topic") + [spec])[0][fam]
    res["vs_fine_resid_knn"] = comp("fine_resid_knn", S("no_routing", "fine_resid_knn") + [spec])[0][fam]
    res["vs_topic_knnlen"] = comp("topic_trained_knnlen", S("no_routing", "topic_trained_knnlen") + [spec])[0][fam]  # amendment 2
    res["beats_topic_at_strongest"] = bool(prim[fam]["ci"][0] > 0 and res["vs_fine_topic"]["ci"][0] > 0)
    print(json.dumps({k: res[k] for k in ("decision", "vs_fine_topic", "vs_fine_resid_knn")}, default=float), flush=True)

    # ---------------------------------------------------------------- the fitted candidate, for H1-H3 and modes
    tuned = tune_family(spec, tr, va, pool)
    router_va = tuned.router.clone().fit(tr)          # validation predictions for fitting the modes
    cv = router_va.components(va)
    router = tuned.router.clone().fit(trn)            # same refit as run_comparison (train + val)
    c = router.components(tst)
    pv, pt = router_va.predict(va), router.predict(tst)
    lat_v = predicted_latency(pool, va.arm_ids, va.prompt_tokens, pv.tokens)
    lat_t = predicted_latency(pool, tst.arm_ids, tst.prompt_tokens, pt.tokens)
    arms = list(tst.arm_ids)
    params = [pool.models[pool.arm(x).model].params_b for x in arms]
    i4, i06 = arms.index("qwen3-4b"), arms.index("qwen3-0.6b")
    Qt = np.where(np.isfinite(tst.Q), tst.Q, np.nan)

    # density (pre-declared): mean top-10 question-space similarity to the training set
    Sim = tst.emb @ trn.emb.T
    dens = np.sort(Sim, axis=1)[:, -10:].mean(1)
    q1, q2 = np.quantile(dens, [1 / 3, 2 / 3])
    terc = np.where(dens <= q1, "sparse", np.where(dens <= q2, "mid", "dense"))
    sp, dn = terc == "sparse", terc == "dense"
    gap = Qt[:, i4] - Qt[:, i06]
    res["H1"] = {"gap_sparse": float(np.nanmean(gap[sp])), "gap_mid": float(np.nanmean(gap[terc == "mid"])),
                 "gap_dense": float(np.nanmean(gap[dn])), "diff_sparse_minus_dense": float(np.nanmean(gap[sp]) - np.nanmean(gap[dn])),
                 "ci": diff_ci(gap[sp], gap[dn]), "tercile_edges": [float(q1), float(q2)]}

    modes = fit_modes(cv["q"], cv["sigma"], cv["mass"], lat_v, np.where(np.isfinite(va.Q), va.Q, 0), va.L, arms, params,
                      econ_ref="qwen3-1.7b", perf_ref="qwen3-4b")
    res["modes"] = {}
    choices = {}
    for name, md in modes.items():
        ch = decide_density(md, c["q"], c["sigma"], c["mass"], lat_t, params)
        choices[name] = ch
        large = np.isin(np.array(arms)[ch], LARGE).astype(float)
        qq, ll = realised(ch, np.where(np.isfinite(tst.Q), tst.Q, 0), tst.L)
        res["modes"][name] = {"config": md.to_dict(), "quality": qq, "latency_s": ll,
                              "large_share": {t: float(large[terc == t].mean()) for t in ("sparse", "mid", "dense")},
                              "arm_share": {x: float((ch == k).mean()) for k, x in enumerate(arms)}}
    for name, ref in (("always_" + x, k) for k, x in enumerate(arms)):
        res["modes"][name] = {"quality": float(np.nanmean(Qt[:, ref])), "latency_s": float(tst.L[:, ref].mean())}
    lb = np.isin(np.array(arms)[choices["balanced"]], LARGE).astype(float)
    res["H2"] = {"large_share_sparse": float(lb[sp].mean()), "large_share_dense": float(lb[dn].mean()),
                 "diff": float(lb[sp].mean() - lb[dn].mean()), "ci": diff_ci(lb[sp], lb[dn])}
    # H3: partial dependence of the predicted qwen3-4b - qwen3-0.6b gap on the density features
    sl = router.density_slice()
    if sl is not None:
        X = c["X"]
        lo_v, hi_v = np.median(X[sp][:, sl], axis=0), np.median(X[dn][:, sl], axis=0)
        Xs, Xd = X.copy(), X.copy()
        Xs[:, sl], Xd[:, sl] = lo_v, hi_v
        gs = router.predict_from_X(Xs, tst)
        gd = router.predict_from_X(Xd, tst)
        d = (gs[:, i4] - gs[:, i06]) - (gd[:, i4] - gd[:, i06])
        res["H3"] = {"pred_gap_if_sparse": float((gs[:, i4] - gs[:, i06]).mean()),
                     "pred_gap_if_dense": float((gd[:, i4] - gd[:, i06]).mean()),
                     "diff": float(d.mean()), "ci": boot_ci(d)}
    else:
        res["H3"] = {"note": "the frozen candidate has no density features"}
    print(json.dumps({k: res[k] for k in ("H1", "H2", "H3")}, default=float), flush=True)

    # ---------------------------------------------------------------- per-question decisions (agent review) + triples
    OUT.mkdir(parents=True, exist_ok=True)
    rows, triples = [], []
    for i in range(len(tst)):
        rec = recs[str(tst.ids[i])]
        top3 = [arms[k] for k in np.argsort(-c["q"][i])[:3]]
        triples.append({"prompt_id": str(tst.ids[i]), "arms": top3, "wave": "more"})
        rows.append({"prompt_id": str(tst.ids[i]), "use_case": str(tst.use_case[i]), "source": str(tst.source[i]),
                     "question": rec["user"][:600], "density": float(dens[i]), "tercile": str(terc[i]),
                     "mass": float(c["mass"][i]),
                     "chosen": {k: arms[v[i]] for k, v in choices.items()},
                     "pred_q": {x: round(float(c["q"][i, k]), 3) for k, x in enumerate(arms)},
                     "sigma": {x: round(float(c["sigma"][i, k]), 3) for k, x in enumerate(arms)},
                     "true_q": {x: (None if not np.isfinite(tst.Q[i, k]) else float(tst.Q[i, k])) for k, x in enumerate(arms)},
                     "latency_s": {x: round(float(tst.L[i, k]), 2) for k, x in enumerate(arms)}})
    write_jsonl(OUT / "decisions.jsonl", rows)
    write_jsonl(OUT / "best3_triples.jsonl", triples)

    if a.extras:
        res["extras"] = extras(pool, arms, tst, Qt, choices, recs, dens)

    res["elapsed_s"] = time.time() - t0
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    write_md(res)
    print(f"done in {res['elapsed_s']:.0f}s -> {OUT}")


def extras(pool, arms, tst, Qt, choices, recs, dens) -> dict:
    out = {}
    ids = [str(i) for i in tst.ids]
    pos = {p: k for k, p in enumerate(ids)}
    # few-shot: same prompts, same arms, with and without the retrieved examples
    fs_dir = ROOT / "runs" / "labels_fewshot"
    fs, fs_lat = {}, {}
    profs = {}

    def prof(a):   # extra arms (phi-4-mini, llama-3.2-1b) are not in the five-model pool
        if a not in profs:
            profs[a] = pool.profile_for_arm(a) if a in pool.arm_ids else load_pool(arm_ids=[a]).profile_for_arm(a)
        return profs[a]

    lat_of = lambda a, g: float(prof(a).latency(np.array([g["prompt_tokens"]], float), np.array([g["completion_tokens"]], float))[0])
    for f in fs_dir.glob("*.jsonl") if fs_dir.exists() else []:
        for g in read_jsonl(f):
            fs[(g["prompt_id"], g["arm"])] = g["score"]
            # latency WITH the examples: the CPU must read the longer prompt (profile x real prompt and answer tokens)
            fs_lat[(g["prompt_id"], g["arm"])] = lat_of(g["arm"], g)
    # extra arms: their answers WITHOUT examples come from their own fresh labels
    extra_base = {}
    for a in sorted({k[1] for k in fs} - set(arms)):
        lf = ROOT / "runs" / "labels_more" / f"{a}.jsonl"
        if lf.exists():
            for g in read_jsonl(lf):
                if g.get("score") is not None:
                    extra_base[(g["prompt_id"], a)] = (g["score"], lat_of(a, g))
    if fs:
        shots = {r["id"]: r["shot_sims"][0] for r in read_jsonl(ROOT / "data" / "fewshot_fresh.jsonl")}
        bins = [(0.75, 0.8), (0.8, 0.85), (0.85, 0.9), (0.9, 1.01)]
        per = {}
        for x in sorted({k[1] for k in fs}):
            for lo, hi in bins:
                pr = [p for p in shots if lo <= shots[p] < hi and (p, x) in fs and p in pos]
                if x not in arms:
                    pr = [p for p in pr if (p, x) in extra_base]
                if not pr:
                    continue
                if x in arms:
                    k = arms.index(x)
                    base = np.array([Qt[pos[p], k] for p in pr])
                    lat0 = [tst.L[pos[p], k] for p in pr]
                else:
                    base = np.array([extra_base[(p, x)][0] for p in pr])
                    lat0 = [extra_base[(p, x)][1] for p in pr]
                shot = np.array([fs[(p, x)] for p in pr])
                per.setdefault(x, {})[f"{lo:.2f}-{hi:.2f}"] = {
                    "n": len(pr), "without": float(np.nanmean(base)), "with": float(np.mean(shot)),
                    "lift_ci": boot_ci(np.nan_to_num(shot - base)),
                    "latency_without": float(np.mean(lat0)), "latency_with": float(np.mean([fs_lat[(p, x)] for p in pr]))}
        out["fewshot_lift"] = per
        # routing + few-shot: same choices; realised quality uses the few-shot answer when top-1 sim >= theta
        theta_curve = {}
        for theta in (0.75, 0.8, 0.85, 0.9):
            row = {}
            for name, ch in choices.items():
                qs, ls = [], []
                for i, p in enumerate(ids):
                    x = arms[ch[i]]
                    use = p in shots and shots[p] >= theta and (p, x) in fs
                    qs.append(fs[(p, x)] if use else Qt[i, ch[i]])
                    ls.append(fs_lat[(p, x)] if use else tst.L[i, ch[i]])
                row[name] = {"quality": float(np.nanmean(qs)), "latency_s": float(np.mean(ls))}
            for name, ch in choices.items():   # same choices without examples, for reference
                row[name + " (no examples)"] = {"quality": float(np.nanmean([Qt[i, ch[i]] for i in range(len(ids))])),
                                                 "latency_s": float(np.mean([tst.L[i, ch[i]] for i in range(len(ids))]))}
            theta_curve[theta] = row
        out["fewshot_routing"] = theta_curve
    # best-of-3: local judge's pick among the router's top three
    jf = ROOT / "runs" / "judge_best3" / "qwen3-4b.jsonl"
    if jf.exists():
        J = {r["prompt_id"]: r for r in read_jsonl(jf)}
        prof = pool.profile_for_arm("qwen3-4b")
        trip = {r["prompt_id"]: r["arms"] for r in read_jsonl(OUT / "best3_triples.jsonl")}
        q_pick, q_or3, q_rand, lat = [], [], [], []
        for i, p in enumerate(ids):
            if p not in J or J[p]["choice_arm"] is None:
                continue
            t3 = [arms.index(x) for x in trip[p]]
            q_pick.append(Qt[i, arms.index(J[p]["choice_arm"])])
            q_or3.append(np.nanmax(Qt[i, t3]))
            q_rand.append(np.nanmean(Qt[i, t3]))
            lat.append(tst.L[i, t3].sum() + prof.latency(np.array([J[p]["prompt_tokens"]]), np.array([3.0]))[0])
        sel = [pos[p] for p in ids if p in J and J[p]["choice_arm"] is not None]
        out["best_of_3"] = {"n": len(q_pick), "quality_judge_pick": float(np.nanmean(q_pick)),
                            "quality_oracle_of_3": float(np.nanmean(q_or3)), "quality_random_of_3": float(np.nanmean(q_rand)),
                            "quality_always_4b": float(np.nanmean(Qt[sel, arms.index("qwen3-4b")])),
                            "quality_performance_mode": float(np.nanmean(Qt[sel, choices["performance"][sel]])),
                            "latency_s": float(np.mean(lat)),
                            "latency_always_4b": float(tst.L[sel, arms.index("qwen3-4b")].mean()),
                            "pick_minus_4b_ci": boot_ci(np.array(q_pick) - Qt[sel, arms.index("qwen3-4b")])}
    return out


def write_md(res):
    fam = res["candidate"]
    P = res["primary"]
    L = [f"# Fresh test: answer-space + density router ({fam})", "",
         f"Pre-registered in reports/prereg_answer_space.md. Train {res['n_train']} prompts, fresh test {res['n_test']}.", "",
         f"**Primary ({fam} vs topic_trained):** {P[fam]['gain']:+.4f} AUC, 95% CI [{P[fam]['ci'][0]:+.4f}, {P[fam]['ci'][1]:+.4f}] "
         f"-> **{res['decision']}**.", "",
         f"Key secondary vs fine_topic: {res['vs_fine_topic']['gain']:+.4f} [{res['vs_fine_topic']['ci'][0]:+.4f}, {res['vs_fine_topic']['ci'][1]:+.4f}]; "
         f"vs fine_resid_knn: {res['vs_fine_resid_knn']['gain']:+.4f} [{res['vs_fine_resid_knn']['ci'][0]:+.4f}, {res['vs_fine_resid_knn']['ci'][1]:+.4f}]; "
         f"vs topic routing with the same kNN length model (quality-only gain): {res['vs_topic_knnlen']['gain']:+.4f} "
         f"[{res['vs_topic_knnlen']['ci'][0]:+.4f}, {res['vs_topic_knnlen']['ci'][1]:+.4f}].", "",
         "| family | AUC | gain vs topic_trained | 95% CI |", "|---|---|---|---|"]
    for f, v in sorted(P.items(), key=lambda kv: -kv[1]["auc"]):
        L.append(f"| {f} | {v['auc']:.4f} | {v['gain']:+.4f} | [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] |")
    h1, h2, h3 = res["H1"], res["H2"], res["H3"]
    L += ["", "## Does sparsity call for a stronger model?", "",
          f"* H1 (data): qwen3-4b minus qwen3-0.6b quality gap: sparse {h1['gap_sparse']:.3f}, mid {h1['gap_mid']:.3f}, "
          f"dense {h1['gap_dense']:.3f}; sparse minus dense {h1['diff_sparse_minus_dense']:+.3f} [{h1['ci'][0]:+.3f}, {h1['ci'][1]:+.3f}].",
          f"* H2 (router, balanced mode): share sent to the large tier: sparse {h2['large_share_sparse']:.0%}, dense "
          f"{h2['large_share_dense']:.0%}; difference {h2['diff']:+.2f} [{h2['ci'][0]:+.2f}, {h2['ci'][1]:+.2f}]."]
    if "diff" in h3:
        L.append(f"* H3 (model): predicted gap with sparse-like density features {h3['pred_gap_if_sparse']:.3f} vs dense-like "
                 f"{h3['pred_gap_if_dense']:.3f}; difference {h3['diff']:+.3f} [{h3['ci'][0]:+.3f}, {h3['ci'][1]:+.3f}].")
    else:
        L.append(f"* H3: {h3['note']}.")
    L += ["", "## Modes (fitted on validation, realised on the fresh test)", "",
          "| mode | quality | latency (s) | large tier: sparse / mid / dense | config |", "|---|---|---|---|---|"]
    for k, v in res["modes"].items():
        if "config" in v:
            ls = v["large_share"]
            cfg = v["config"]
            L.append(f"| {k} | {v['quality']:.3f} | {v['latency_s']:.1f} | {ls['sparse']:.0%} / {ls['mid']:.0%} / {ls['dense']:.0%} | "
                     f"lam={cfg['lam']}, kappa={cfg['kappa']}, tau={cfg['tau']:.3g}, sparse needs >= {cfg['min_params_sparse']}B |")
        else:
            L.append(f"| {k} | {v['quality']:.3f} | {v['latency_s']:.1f} | | |")
    if "extras" in res:
        ex = res["extras"]
        if "best_of_3" in ex:
            b = ex["best_of_3"]
            L += ["", "## Best-of-3 (local judge qwen3-4b picks among the router's top three)", "",
                  f"n={b['n']}: judge pick {b['quality_judge_pick']:.3f}, random of the 3 {b['quality_random_of_3']:.3f}, oracle of the 3 "
                  f"{b['quality_oracle_of_3']:.3f}, always qwen3-4b {b['quality_always_4b']:.3f}, performance mode {b['quality_performance_mode']:.3f}. "
                  f"Latency {b['latency_s']:.1f}s vs {b['latency_always_4b']:.1f}s for always-4B. Pick minus 4B: "
                  f"[{b['pick_minus_4b_ci'][0]:+.3f}, {b['pick_minus_4b_ci'][1]:+.3f}]."]
        if "fewshot_lift" in ex:
            L += ["", "## Few-shot retrieval: quality and CPU latency by top-1 similarity", "",
                  "| arm | sim bin | n | quality without | with | lift 95% CI | latency without (s) | with (s) |", "|---|---|---|---|---|---|---|---|"]
            for x, bb in ex["fewshot_lift"].items():
                for b, v in bb.items():
                    L.append(f"| {x} | {b} | {v['n']} | {v['without']:.3f} | {v['with']:.3f} | [{v['lift_ci'][0]:+.3f}, {v['lift_ci'][1]:+.3f}] | "
                             f"{v['latency_without']:.1f} | {v['latency_with']:.1f} |")
            L += ["", "Routing + few-shot (same choices; examples used when top-1 similarity >= theta): quality / latency (s)", "",
                  "| theta | " + " | ".join(ex["fewshot_routing"][0.75]) + " |", "|---|" + "---|" * len(ex["fewshot_routing"][0.75])]
            for th, row in ex["fewshot_routing"].items():
                L.append(f"| {th} | " + " | ".join(f"{v['quality']:.3f} / {v['latency_s']:.1f}" for v in row.values()) + " |")
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
