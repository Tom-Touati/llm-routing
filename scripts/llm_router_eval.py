"""LLM-as-router vs topic routing and the cluster router on the fresh test (EXPLORATORY, not
pre-registered). Same protocol as scripts/fresh_test.py: train = wave 1 + wave-2 `train`, test =
wave-2 `fresh_test` minus near-duplicates (cosine >= 0.95) of any training prompt; inner
validation split (seed 14, 82/18); each family tuned on validation with tune_family, then refit
on train+val. Paired stratified bootstrap (by use case, B resamples, seed 0) for every gain vs
topic_trained.

The router's own CPU cost: for each question, the router model's latency on the CPU profile for
its prompt tokens + 1 output token, added to every model's latency for that router only. The
latency range (lo, hi) of the path AUC stays the single models' range without overhead.

  python scripts/llm_router_eval.py --router-models qwen3-1.7b qwen3-4b [--B 2000]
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
sys.path.insert(0, str(ROOT / "scripts"))

from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval import curves as C  # noqa: E402
from llm_router.eval.experiment import _path_auc, concat_data, default_specs, router_policies, tune_family  # noqa: E402
from llm_router.eval.ratios import default_tau, target_arm  # noqa: E402
from llm_router.eval.stats import ci, stratified_bootstrap_weights  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.routers.llm_router import LETTER_ARM, LETTERS, LLMPickRawRouter, llm_specs, load_llm_labels  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402

from fresh_test import MAIN_ARMS, load_all, near_dup_to  # noqa: E402

RIVALS = ["no_routing", "topic_trained", "cluster", "topic_trained_knnlen"]
# Tokens of the system turn (system prompt via the server's /tokenize + 5 chat-template tokens), the
# prefix a deployed router would keep in its KV cache. Measured on the qwen3 tokenizer (both router models).
SYS_PREFIX_TOKENS = {"pick_prompt_tokens": 333 + 5, "diff_prompt_tokens": 87 + 5}
BASE_FAMILIES = ["llm_pick_raw", "llm_pick_cal", "llm_difficulty", "topic_llm_difficulty"]


def overhead_s(pool, router_model: str, labels: dict, ids, key: str, cached_prefix: bool = False) -> np.ndarray:
    prof = pool.profile_for_arm(router_model)
    pt = np.array([labels[str(i)][key] if str(i) in labels else np.nan for i in ids], dtype=float)
    pt = np.where(np.isfinite(pt), pt, np.nanmedian(pt) if np.isfinite(pt).any() else 400.0)
    if cached_prefix:
        pt = np.maximum(pt - SYS_PREFIX_TOKENS[key], 1.0)
    return prof.latency(pt, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router-models", nargs="+", default=["qwen3-1.7b", "qwen3-4b"])
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "reports" / "llm_router"))
    ap.add_argument("--allow-partial", action="store_true", help="plumbing check: missing labels -> uniform")
    a = ap.parse_args()
    t0 = time.time()
    pool = load_pool(arm_ids=MAIN_ARMS)
    d1, d2, s2 = load_all(pool)
    train = concat_data(d1, d2.subset(np.flatnonzero(s2 == "train")))
    test = d2.subset(np.flatnonzero(s2 == "fresh_test"))
    keep = ~near_dup_to(train.emb, test.emb)
    test = test.subset(np.flatnonzero(keep))
    add = lambda d: replace(d, emb_q=d.emb, D=None)
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    tr = add(train.subset(np.flatnonzero(inner == "train")))
    va = add(train.subset(np.flatnonzero(inner == "val")))
    te = add(test)
    trva = concat_data(tr, va)
    print(f"train {len(tr)}, val {len(va)}, fresh test {len(te)} (dropped {int((~keep).sum())} near-duplicates)", flush=True)

    labels = {m: load_llm_labels(ROOT / "runs" / "llm_router" / f"{m}.jsonl") for m in a.router_models}
    for m, lab in labels.items():
        cov = {n: float(np.mean([str(i) in lab for i in d.ids])) for n, d in (("train", tr), ("val", va), ("test", te))}
        print(f"{m}: {len(lab)} labelled; coverage {cov}", flush=True)
        if min(cov.values()) < 0.999 and not a.allow_partial:
            sys.exit(f"{m}: labels incomplete")

    specs_all = {s.family: s for s in default_specs(None, fast=True)}
    specs = [specs_all[f] for f in RIVALS]
    for m in a.router_models:
        specs += llm_specs(labels[m], tag=m)

    singles = C.single_arm_policies(te.Q, te.L, te.arm_ids)
    lo, hi = C.latency_range(singles)
    W = stratified_bootstrap_weights(te.use_case, B=a.B, seed=0)

    fam_ps, tuning, meta = {}, {}, {}
    for s in specs:
        t1 = time.time()
        tuned = tune_family(s, tr, va, pool)
        r = tuned.router.fit(trva)
        ps, _, _ = router_policies(r, te, pool)
        fam_ps[s.family] = ps
        tuning[s.family] = {"selected": r.name, "val_auc": tuned.val_auc, "grid": tuned.grid}
        print(f"{s.family}: {r.name} val {tuned.val_auc:.4f} ({time.time() - t1:.0f}s)", flush=True)
        if "@" in s.family:
            base, m = s.family.split("@")
            key = "pick_prompt_tokens" if base.startswith("llm_pick") else "diff_prompt_tokens"
            ov = overhead_s(pool, m, labels[m], te.ids, key)
            ovc = overhead_s(pool, m, labels[m], te.ids, key, cached_prefix=True)
            fam_ps[s.family + "+overhead"] = C.PolicySet(s.family + "+overhead", ps.Qsel, ps.Lsel + ov[None, :], ps.labels)
            fam_ps[s.family + "+overhead_cached"] = C.PolicySet(s.family + "+overhead_cached", ps.Qsel, ps.Lsel + ovc[None, :], ps.labels)
            meta[s.family] = {"base": base, "router_model": m, "overhead_mean_s": float(ov.mean()),
                              "overhead_cached_mean_s": float(ovc.mean()),
                              "overhead_median_s": float(np.median(ov)), "prompt_tokens_mean": float(np.mean(
                                  [labels[m][str(i)][key] for i in te.ids if str(i) in labels[m]]))}

    point = {f: _path_auc(ps, lo, hi) for f, ps in fam_ps.items()}
    boot = {f: np.array([_path_auc(ps, lo, hi, W[b]) for b in range(a.B)]) for f, ps in fam_ps.items()}
    summary = {}
    for f in fam_ps:
        row = {"auc": point[f], "auc_ci": ci(boot[f])}
        for rv in ("topic_trained", "cluster", "topic_trained_knnlen"):
            d = boot[f] - boot[rv]
            row[f"gain_vs_{rv}"] = point[f] - point[rv]
            row[f"gain_vs_{rv}_ci"] = ci(d)
            row[f"p_le_{rv}"] = float((d <= 0).mean())
        summary[f] = row

    # Direct pick vs the cheapest satisfactory model (tau as in eval/ratios: 1 pass/fail, 0.8 graded).
    graders = {r["id"]: r["grader"] for r in read_jsonl(ROOT / "data" / "benchmark_more.jsonl")}
    tau = default_tau([graders[str(i)] for i in te.ids])
    Qf = np.where(np.isfinite(te.Q), te.Q, -np.inf)
    answerable = (Qf >= tau[:, None] - 1e-9).any(1)
    tgt = target_arm(te.Q, te.L, tau)
    agree = {"n_test": len(te), "n_answerable": int(answerable.sum()),
             "target_share": {te.arm_ids[k]: float(np.mean(tgt[answerable] == k)) for k in range(len(te.arm_ids))}}
    Qz = np.where(np.isfinite(te.Q), te.Q, 0.0)
    rr = np.arange(len(te))
    for m in a.router_models:
        P = LLMPickRawRouter(labels[m])._pick(te)
        pick = P.argmax(1)
        ok = Qf[rr, pick] >= tau - 1e-9
        rows = [labels[m][str(i)] for i in te.ids if str(i) in labels[m]]
        agree[m] = {
            "agree_with_cheapest_correct": float(np.mean(pick[answerable] == tgt[answerable])),
            "pick_is_correct_on_answerable": float(np.mean(ok[answerable])),
            "pick_share": {te.arm_ids[k]: float(np.mean(pick == k)) for k in range(len(te.arm_ids))},
            "argmax_policy": {"quality": float(Qz[rr, pick].mean()), "latency_s": float(te.L[rr, pick].mean()),
                              "latency_with_overhead_s": float(te.L[rr, pick].mean() + meta[f"llm_pick_raw@{m}"]["overhead_mean_s"])},
            "pick_mass_mean": float(np.mean([r["pick_mass"] for r in rows])),
            "diff_mass_mean": float(np.mean([r["diff_mass"] for r in rows])),
            "diff_expected_mean": float(np.mean([sum(int(k) * v for k, v in r["diff"].items()) for r in rows])),
            "diff_argmax_share": {d: float(np.mean([max(r["diff"], key=r["diff"].get) == d for r in rows])) for d in "12345"},
        }
    sa_lat, sa_q = singles.means()
    out = {"exploratory": True, "protocol": "scripts/fresh_test.py (train wave1+wave2 train, test fresh_test minus near-dups 0.95)",
           "n": {"train": len(tr), "val": len(va), "test": len(te)}, "B": a.B, "latency_range": [lo, hi],
           "single_arms": {lab: {"latency_s": float(l), "quality": float(q)} for lab, l, q in zip(singles.labels, sa_lat, sa_q)},
           "summary": summary, "overhead": meta, "agreement": agree, "tuning": tuning,
           "letters": {l: LETTER_ARM[l] for l in LETTERS}, "elapsed_s": time.time() - t0}
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "results.json").write_text(json.dumps(out, indent=1, default=float))
    (dest / "results.md").write_text(render(out, a.router_models), encoding="utf-8")
    print(render(out, a.router_models))


def f4(x):
    return f"{x:+.4f}"


def render(out, models) -> str:
    S, M, A = out["summary"], out["overhead"], out["agreement"]
    n = out["n"]
    L = ["# LLM-as-router on the fresh test (exploratory, not pre-registered)", "",
         f"Protocol of `scripts/fresh_test.py`: train {n['train']} + val {n['val']} (wave 1 + wave-2 train, inner split seed 14), "
         f"fresh test {n['test']} questions; each family tuned on validation, refit on train+val; path AUC over "
         f"[{out['latency_range'][0]:.1f} s, {out['latency_range'][1]:.1f} s]; paired stratified bootstrap B={out['B']}. "
         "Every family uses the default kNN answer-length model; only the quality signal differs "
         "(topic_trained keeps its own per-model median length; `topic_trained_knnlen` is the length-matched variant).", "",
         "Router LLM prompts and the A-E model descriptions: `src/llm_router/routers/llm_router.py`; labels: "
         "`scripts/llm_router_label.py` -> `runs/llm_router/<router_model>.jsonl` (one request per signal, max_tokens 1, top-20 logprobs, "
         "thinking off).", "", "## Rivals", "", "| family | AUC | gain vs topic_trained | 95% CI |", "|---|---|---|---|"]
    for f in RIVALS:
        v = S[f]
        L.append(f"| {f} | {v['auc']:.4f} | {f4(v['gain_vs_topic_trained'])} | [{f4(v['gain_vs_topic_trained_ci'][0])}, {f4(v['gain_vs_topic_trained_ci'][1])}] |")
    L += ["", "## LLM routers", "",
          "Overhead = the router model's CPU latency for its prompt + 1 output token (artifacts/cpu_profile.json), added to every "
          "model's latency for that router.", "",
          "| router model | family | AUC | gain vs topic_trained (95% CI) | with overhead: AUC | gain vs topic_trained (95% CI) | mean overhead |",
          "|---|---|---|---|---|---|---|"]
    rows_cached = []
    for m in models:
        for b in BASE_FAMILIES:
            f = f"{b}@{m}"
            v, w = S[f], S[f + "+overhead"]
            L.append(f"| {m} | {b} | {v['auc']:.4f} | {f4(v['gain_vs_topic_trained'])} [{f4(v['gain_vs_topic_trained_ci'][0])}, "
                     f"{f4(v['gain_vs_topic_trained_ci'][1])}] | {w['auc']:.4f} | {f4(w['gain_vs_topic_trained'])} "
                     f"[{f4(w['gain_vs_topic_trained_ci'][0])}, {f4(w['gain_vs_topic_trained_ci'][1])}] | {M[f]['overhead_mean_s']:.2f} s |")
            c = S[f + "+overhead_cached"]
            rows_cached.append(f"| {m} | {b} | {c['auc']:.4f} | {f4(c['gain_vs_topic_trained'])} [{f4(c['gain_vs_topic_trained_ci'][0])}, "
                               f"{f4(c['gain_vs_topic_trained_ci'][1])}] | {M[f]['overhead_cached_mean_s']:.2f} s |")
    L += ["", "Secondary: overhead if the router keeps its system prompt in the KV cache (only the question and the chat "
          f"wrapper are prefilled; system turn = {SYS_PREFIX_TOKENS['pick_prompt_tokens']} tokens for the pick prompt, "
          f"{SYS_PREFIX_TOKENS['diff_prompt_tokens']} for the difficulty prompt):", "",
          "| router model | family | AUC | gain vs topic_trained (95% CI) | mean overhead |", "|---|---|---|---|---|"] + rows_cached
    L += ["", "Gain vs the cluster router (shipped) and vs the length-matched topic router, without overhead:", "",
          "| router model | family | gain vs cluster (95% CI) | gain vs topic_trained_knnlen (95% CI) |", "|---|---|---|---|"]
    for m in models:
        for b in BASE_FAMILIES:
            v = S[f"{b}@{m}"]
            L.append(f"| {m} | {b} | {f4(v['gain_vs_cluster'])} [{f4(v['gain_vs_cluster_ci'][0])}, {f4(v['gain_vs_cluster_ci'][1])}] | "
                     f"{f4(v['gain_vs_topic_trained_knnlen'])} [{f4(v['gain_vs_topic_trained_knnlen_ci'][0])}, "
                     f"{f4(v['gain_vs_topic_trained_knnlen_ci'][1])}] |")
    L += ["", "Path AUC convention (`curves.path_area`): a latency budget below a router's cheapest operating point is credited "
          "with that point's quality. A router whose overhead pushes it past the low budgets is therefore not penalised for "
          "missing them, so the with-overhead losses above are, if anything, understated."]
    L += ["", "## Does the direct pick name the cheapest model that answers correctly?", "",
          f"Cheapest satisfactory model per question (score >= 1 for pass/fail graders, >= 0.8 for graded ones; "
          f"{A['n_answerable']} of {A['n_test']} test questions have one). Share of answerable questions where each model is that target: "
          + ", ".join(f"{k} {v:.0%}" for k, v in A["target_share"].items()) + ".", "",
          "| router model | agrees with cheapest correct | pick answers correctly | argmax-pick policy: quality / latency (+overhead) | pick share |",
          "|---|---|---|---|---|"]
    for m in models:
        g = A[m]
        ap = g["argmax_policy"]
        L.append(f"| {m} | {g['agree_with_cheapest_correct']:.1%} | {g['pick_is_correct_on_answerable']:.1%} | "
                 f"{ap['quality']:.3f} / {ap['latency_s']:.1f} s ({ap['latency_with_overhead_s']:.1f} s) | "
                 + ", ".join(f"{k} {v:.0%}" for k, v in g["pick_share"].items()) + " |")
    L += ["", "(Always naming one model agrees with the cheapest correct model as often as that model's target share above.)", "",
          "Signal quality: " + "; ".join(
              f"{m}: top-20 mass on a valid letter {A[m]['pick_mass_mean']:.3f}, on a valid digit {A[m]['diff_mass_mean']:.3f}; "
              f"difficulty argmax shares " + ", ".join(f"{d}: {s:.0%}" for d, s in A[m]["diff_argmax_share"].items())
              for m in models) + ".", "", "Single models on this test:", ""]
    for lab, v in out["single_arms"].items():
        L.append(f"- {lab}: quality {v['quality']:.3f}, latency {v['latency_s']:.1f} s")
    L += ["", "Selected configurations (validation):", ""]
    for f, t in out["tuning"].items():
        L.append(f"- {f}: `{t['selected']}` (val AUC {t['val_auc']:.4f})")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
