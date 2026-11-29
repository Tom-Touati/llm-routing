"""Evaluation framework for any router: routing ratios, statistical error patterns, sanity checks.

Input: a decisions.jsonl with one row per test question (the format of reports/answer_space/fresh/decisions.jsonl):
  prompt_id, use_case, source, chosen {mode: arm}, pred_q {arm: q}, true_q {arm: q | null}, latency_s {arm: s}
  optional: density (mean top-10 bge-small similarity to the router's training set), route_ms,
            judge_q {arm: q} (agent-judge scores, used with --quality judge)

  python scripts/eval_framework.py --decisions <path> --name <name> [--train-ids <file>] [--quality auto|judge]
         [--engine] [--paraphrases <jsonl>] [--best3 <jsonl>]

Writes reports/eval_framework/<name>/
  summary.md     R1-R3 per mode at the top (src/llm_router/eval/ratios.py, never re-derived), then outcome classes,
                 flagged slices, sanity checks
  ratios.json, slices.csv, flagged.json, sanity.json
  flagged_samples.jsonl   up to 12 questions per flagged slice with every model's answer, for the pattern write-up

Error patterns: for every slice (use case, source, density tercile, prompt-length tercile, chosen arm) and mode,
the mean regret inside the slice minus the mean regret outside it, bootstrap CI and two-sided p-value; Holm
correction over all slice tests of one metric. Regret vs the oracle (best model on that question) and vs the
target (cheapest satisfactory model, ratios.target_arm), plus latency wasted vs the target.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.eval.ratios import default_tau, ratios, target_arm  # noqa: E402
from llm_router.io_utils import read_jsonl, write_jsonl  # noqa: E402

OUT_ROOT = ROOT / "reports" / "eval_framework"
MODE_ORDER = [("fast", "economic"), ("balanced",), ("accurate", "performance")]
LABEL_DIRS = ["labels", "labels_more", "labels_fresh_agent"]
METRICS = ("regret_oracle", "regret_target", "latency_waste_s")


# ----------------------------------------------------------------------------------------------- loading
def load_records(ids=None) -> dict:
    recs = {}
    for p in ("benchmark.jsonl", "benchmark_more.jsonl", "fresh_set_agent.jsonl"):
        f = ROOT / "data" / p
        if f.exists():
            for r in read_jsonl(f):
                if ids is None or r["id"] in ids:
                    recs[r["id"]] = r
    return recs


def emb_ids(ids, recs) -> np.ndarray:
    """bge-small embeddings of each prompt's routing text, through the loader's per-prompt cache (data/cache)."""
    from llm_router.matrix import embed_cached
    return embed_cached(list(ids), [recs[i]["user"] for i in ids], "BAAI/bge-small-en-v1.5", "fastembed")


def load_answers(ids, arms) -> dict:
    """(prompt_id, arm) -> label row (text, score, tokens), from every label directory."""
    out = {}
    for d in LABEL_DIRS:
        for a in arms:
            f = ROOT / "runs" / d / f"{a}.jsonl"
            if f.exists():
                for g in read_jsonl(f):
                    if g["prompt_id"] in ids:
                        out[(g["prompt_id"], a)] = g
    return out


class Decisions:
    def __init__(self, rows: list[dict], quality: str = "auto"):
        self.rows = rows
        self.arms = list(rows[0]["true_q"])
        self.modes = list(rows[0]["chosen"])
        A = {a: k for k, a in enumerate(self.arms)}
        self.ids = np.array([r["prompt_id"] for r in rows])
        self.use_case = np.array([r.get("use_case", "?") for r in rows])
        self.source = np.array([r.get("source", "?") for r in rows])
        key = "judge_q" if quality == "judge" else "true_q"
        nan = float("nan")
        self.Q = np.array([[nan if r[key].get(a) is None else float(r[key][a]) for a in self.arms] for r in rows])
        self.Q_auto = np.array([[nan if r["true_q"].get(a) is None else float(r["true_q"][a]) for a in self.arms] for r in rows])
        self.L = np.array([[float(r["latency_s"][a]) for a in self.arms] for r in rows])
        self.P = np.array([[float(r["pred_q"].get(a, nan)) for a in self.arms] for r in rows]) if "pred_q" in rows[0] else None
        self.choice = {m: np.array([A[r["chosen"][m]] for r in rows]) for m in self.modes}
        self.density = np.array([r.get("density", nan) for r in rows], dtype=float)
        self.route_ms = np.array([r.get("route_ms", nan) for r in rows], dtype=float)


# ----------------------------------------------------------------------------------------------- statistics
def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def slice_test(x: np.ndarray, inside: np.ndarray, B: int, rng) -> tuple[float, list, float]:
    """mean(x | inside) - mean(x | outside): bootstrap CI (resampling each side) and a two-sided Welch-z p-value
    (analytic, so Holm over hundreds of tests is not limited by the bootstrap's 1/B resolution)."""
    from math import erfc, sqrt
    a, b = x[inside], x[~inside]
    d = a.mean() - b.mean()
    ia = rng.integers(0, len(a), (B, len(a)))
    ib = rng.integers(0, len(b), (B, len(b)))
    bd = a[ia].mean(1) - b[ib].mean(1)
    se = sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    p = 1.0 if se == 0 else float(erfc(abs(d) / se / sqrt(2)))
    return float(d), [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))], p


def one_sample(x: np.ndarray, B: int, rng) -> tuple[float, list, float]:
    """mean(x) with bootstrap CI and a two-sided z p-value (paired router-minus-reference differences)."""
    from math import erfc, sqrt
    d = float(x.mean())
    bd = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    se = x.std(ddof=1) / sqrt(len(x))
    p = 1.0 if se == 0 else float(erfc(abs(d) / se / sqrt(2)))
    return d, [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))], p


def swap_labels(dec, ref, m) -> np.ndarray:
    c, cr = dec.choice[m], ref.choice[m]
    lab = np.array([f"{ref.arms[j]}->{dec.arms[k]}" for j, k in zip(cr, c)], dtype=object)
    lab[c == cr] = "same"
    return lab


def mode_lams() -> dict:
    meta = json.loads((ROOT / "artifacts" / "router" / "router.json").read_text())
    return {k: float(v.get("lam", 0.0)) for k, v in meta.get("modes", {}).items()}


def terciles(v: np.ndarray, names=("low", "mid", "high")) -> np.ndarray:
    ok = np.isfinite(v)
    out = np.full(len(v), "n/a", dtype=object)
    if ok.sum() >= 9:
        q1, q2 = np.quantile(v[ok], [1 / 3, 2 / 3])
        out[ok] = np.where(v[ok] <= q1, names[0], np.where(v[ok] <= q2, names[1], names[2]))
    return out


def per_question(dec: Decisions, tau, m: str) -> dict:
    n = len(dec.ids)
    r = np.arange(n)
    Qz = np.where(np.isfinite(dec.Q), dec.Q, 0.0)
    c = dec.choice[m]
    t = target_arm(dec.Q, dec.L, tau)
    qr, qt, qo = Qz[r, c], Qz[r, t], Qz.max(1)
    lr, lt = dec.L[r, c], dec.L[r, t]
    # target = cheapest satisfactory arm, so a different arm is either worse (underpowered) or slower (overpaid)
    cls = np.where(c == t, "on_target", np.where(qr < qt - 1e-9, "underpowered", "overpaid"))
    return {"regret_oracle": qo - qr, "regret_target": qt - qr, "latency_waste_s": lr - lt, "class": cls, "target": t}


# ----------------------------------------------------------------------------------------------- sanity checks
def check(name, ok, value, detail="") -> dict:
    status = ok if isinstance(ok, str) else ("n/a" if ok is None else ("PASS" if ok else "FAIL"))
    return {"check": name, "status": status, "value": value, "detail": detail}


def sanity(dec: Decisions, recs, tau, a, emb_fn) -> list[dict]:
    S = []
    n = len(dec.ids)
    Qz = np.where(np.isfinite(dec.Q), dec.Q, 0.0)
    # 1. train/test overlap
    if a.train_ids:
        tr = [l.strip() for l in open(a.train_ids, encoding="utf-8") if l.strip()]
        inter = len(set(tr) & set(dec.ids))
        try:
            Xte = emb_ids(list(dec.ids), recs)
            trr = load_records(set(tr))
            Xtr = emb_ids([i for i in tr if i in trr], trr)
            mx = np.concatenate([(Xte[s:s + 512] @ Xtr.T).max(1) for s in range(0, n, 512)])
            nd = int((mx >= 0.95).sum())
        except Exception as e:  # embedder unavailable
            nd, mx = None, None
            print("overlap embedding skipped:", e)
        S.append(check("no train/test id overlap", inter == 0, inter, f"{len(tr)} training ids"))
        S.append(check("no near-duplicates of training in test (cos >= 0.95)", None if nd is None else nd == 0, nd,
                       "" if mx is None else f"max similarity {mx.max():.3f}, median {np.median(mx):.3f}"))
        if mx is not None and not np.isfinite(dec.density).any():
            dec.density = mx  # fall back to nearest-neighbour similarity for the density slices
    else:
        S.append(check("no train/test id overlap", None, None, "pass --train-ids to check"))
    # 2. oracle >= router >= worst arm (per mode, mean quality)
    for m in dec.modes:
        qr = Qz[np.arange(n), dec.choice[m]].mean()
        orc, worst = Qz.max(1).mean(), np.nanmean(dec.Q, 0).min()
        S.append(check(f"oracle >= router >= worst arm [{m}]", bool(orc + 1e-9 >= qr >= worst - 1e-9), round(float(qr), 4),
                       f"oracle {orc:.4f}, worst arm {worst:.4f}"))
    # 3. always-arm means reproduce the label files
    ans = load_answers(set(dec.ids), dec.arms)
    diffs = []
    for k, arm in enumerate(dec.arms):
        pairs = [(dec.Q_auto[i, k], ans[(pid, arm)]["score"]) for i, pid in enumerate(dec.ids)
                 if (pid, arm) in ans and ans[(pid, arm)].get("score") is not None and np.isfinite(dec.Q_auto[i, k])
                 and recs.get(pid, {}).get("grader") != "judge_reference"]
        if pairs:
            x = np.array(pairs)
            diffs.append(abs(x[:, 0].mean() - x[:, 1].mean()))
    S.append(check("always-arm means reproduce the label files", None if not diffs else max(diffs) < 1e-6,
                   None if not diffs else float(max(diffs)), f"{len(diffs)} arms compared (auto-graded rows)"))
    # 4. mode ordering: latency and quality non-decreasing fast -> balanced -> accurate
    order = [next((m for m in grp if m in dec.modes), None) for grp in MODE_ORDER]
    order = [m for m in order if m]
    if len(order) >= 2:
        lat = [dec.L[np.arange(n), dec.choice[m]].mean() for m in order]
        q = [Qz[np.arange(n), dec.choice[m]].mean() for m in order]
        S.append(check("mode ordering: latency non-decreasing", all(x <= y + 1e-9 for x, y in zip(lat, lat[1:])),
                       [round(float(x), 2) for x in lat], " <= ".join(order)))
        S.append(check("mode ordering: quality non-decreasing", all(x <= y + 0.005 for x, y in zip(q, q[1:])),
                       [round(float(x), 4) for x in q], " <= ".join(order) + " (0.005 tolerance)"))
    # 5. choice distribution not degenerate
    for m in dec.modes:
        sh = np.bincount(dec.choice[m], minlength=len(dec.arms)) / n
        S.append(check(f"choice distribution not degenerate [{m}]", bool(sh.max() < 0.95 and (sh > 0.05).sum() >= 2),
                       {x: round(float(s), 3) for x, s in zip(dec.arms, sh)}, "max share < 0.95 and >= 2 arms above 5%"))
    # 6. calibration of predicted quality
    if dec.P is not None and np.isfinite(dec.P).any():
        p, y = dec.P.ravel(), dec.Q.ravel()
        ok = np.isfinite(p) & np.isfinite(y)
        p, y = np.clip(p[ok], 0, 1), y[ok]
        bins = np.minimum((p * 10).astype(int), 9)
        rel = [(float(p[bins == b].mean()), float(y[bins == b].mean()), int((bins == b).sum())) for b in range(10) if (bins == b).sum()]
        ece = sum(abs(pp - yy) * c for pp, yy, c in rel) / len(p)
        slope = float(np.polyfit(p, y, 1)[0]) if p.std() > 0 else float("nan")
        # relative calibration: does the predicted per-question ranking of arms carry information?
        Pr, Yr = dec.P - np.nanmean(dec.P, 1, keepdims=True), dec.Q - np.nanmean(dec.Q, 1, keepdims=True)
        okr = np.isfinite(Pr) & np.isfinite(Yr)
        rcorr = float(np.corrcoef(Pr[okr], Yr[okr])[0, 1])
        S.append(check("calibration: expected calibration error < 0.10", bool(ece < 0.10), round(ece, 4),
                       f"slope {slope:.2f}; reliability (pred, real, n): " + ", ".join(f"({a_:.2f},{b_:.2f},{c})" for a_, b_, c in rel)))
        S.append(check("relative prediction carries signal (corr of within-question deviations > 0)", bool(rcorr > 0),
                       round(rcorr, 4), "correlation of pred_q - row mean with true_q - row mean"))
    # 6b. predicted latency calibrated per arm (needs pred_latency_s): median realised / predicted within [0.5, 2],
    #     on all questions and on the questions where the router actually chose that arm (selection makes it worse)
    if "pred_latency_s" in dec.rows[0]:
        PL = np.array([[float(r["pred_latency_s"][x]) for x in dec.arms] for r in dec.rows])
        for k, x in enumerate(dec.arms):
            ratio = dec.L[:, k] / np.maximum(PL[:, k], 1e-3)
            chosen = np.zeros(n, bool)
            for m in dec.modes:
                chosen |= dec.choice[m] == k
            rc = float(np.median(ratio[chosen])) if chosen.sum() >= 10 else float("nan")
            worst = {m: float(np.median(ratio[dec.choice[m] == k])) for m in dec.modes if (dec.choice[m] == k).sum() >= 10}
            ok = 0.5 <= np.median(ratio) <= 2 and all(0.5 <= v <= 2 for v in worst.values())
            S.append(check(f"predicted latency calibrated [{x}]", bool(ok), round(float(np.median(ratio)), 2),
                           "median realised/predicted; when chosen, per mode: " + ", ".join(f"{m} {v:.2f}" for m, v in worst.items())))
    # 7. graders give full marks to the gold answer
    try:
        from llm_router.answer_space import load_golden, shot_answer
        from llm_router.data.graders import grade
        golden = load_golden()
        g_scores = []
        for pid in dec.ids:
            r = recs.get(pid)
            if r is None:
                continue
            ans_ = shot_answer(r, golden)
            if ans_ is not None:
                g_scores.append(grade(r["grader"], ans_, r["gold"]).score)
        if g_scores:
            g_scores = np.array(g_scores)
            S.append(check("graders give 1.0 to the gold answer", bool((g_scores >= 0.999).mean() >= 0.98),
                           round(float((g_scores >= 0.999).mean()), 4), f"{len(g_scores)} questions with a formattable gold answer"))
    except Exception as e:
        S.append(check("graders give 1.0 to the gold answer", None, None, f"skipped: {e!r}"[:200]))
    # 8. latency profile monotone in model size
    from llm_router.arms import load_pool
    pool = load_pool(arm_ids=dec.arms)
    params = [pool.models[pool.arm(x).model].params_b for x in dec.arms]
    tps = [pool.profile_for_arm(x).decode_tps for x in dec.arms]
    o = np.argsort(params)
    mono = all(tps[o[i]] >= tps[o[i + 1]] for i in range(len(o) - 1))
    S.append(check("CPU decode speed decreases with model size", mono,
                   {dec.arms[i]: round(float(tps[i]), 2) for i in o}, "params_b ascending"))
    lat_mean = dec.L.mean(0)
    S.append(check("mean realised latency per arm (CPU profile x actual tokens)", "INFO",
                   {x: round(float(v), 2) for x, v in zip(dec.arms, lat_mean)},
                   "not required to be monotone: an arm that writes longer answers is slower than a bigger one"))
    # 9. router overhead
    if np.isfinite(dec.route_ms).any():
        rm = dec.route_ms[np.isfinite(dec.route_ms)]
        S.append(check(f"router overhead p95 < {a.overhead_ms:.0f} ms", bool(np.quantile(rm, 0.95) < a.overhead_ms),
                       round(float(np.quantile(rm, 0.95)), 1), f"median {np.median(rm):.1f} ms over {len(rm)} routings; {machine()}"))
    else:
        S.append(check("router overhead", None, None, "no route_ms in decisions (use --engine)"))
    # 10. shuffled-label control (scripts/make_decisions.py shuffled): learned gain must vanish without per-question signal
    sc = OUT_ROOT / "shuffled_control.json"
    if sc.exists():
        c = json.loads(sc.read_text())
        f = c["family"]
        g, ci = c["shuffled"][f]["gain_vs_rival"], c["shuffled"][f]["ci"]
        real = (c.get("real") or {}).get(f) or {}
        S.append(check(f"shuffled-label control: {f} gain vs topic ~0", bool(ci[0] <= 0 <= ci[1] and abs(g) < 0.003), round(float(g), 4),
                       f"CI [{ci[0]:+.4f}, {ci[1]:+.4f}] with labels shuffled within use case (development CV); "
                       f"real labels {real.get('gain_vs_rival', float('nan')):+.4f}"))
    else:
        S.append(check("shuffled-label control", None, None, "run scripts/make_decisions.py shuffled"))
    # 11. judge position bias (best-of-3)
    S += best3_bias(a.best3)
    return S


def best3_bias(path) -> list[dict]:
    files = [Path(path)] if path else sorted((ROOT / "runs" / "judge_best3").glob("*.jsonl"))
    out = []
    for f in files:
        if not f.exists():
            continue
        rows = [r for r in read_jsonl(f) if r.get("choice") in (1, 2, 3, "1", "2", "3")]
        if len(rows) < 30:
            continue
        c = Counter(int(r["choice"]) for r in rows)
        obs = np.array([c.get(k, 0) for k in (1, 2, 3)], float)
        exp = obs.sum() / 3
        chi2 = float(((obs - exp) ** 2 / exp).sum())
        p = float(np.exp(-chi2 / 2))  # chi-square survival function with 2 degrees of freedom
        out.append(check(f"best-of-3 judge position bias [{f.stem}]", p > 0.01, {k: int(v) for k, v in zip((1, 2, 3), obs)},
                         f"chi2 {chi2:.1f}, p {p:.3g} (order shuffled per prompt, so positions should be uniform)"))
    if not out:
        out.append(check("best-of-3 judge position bias", None, None, "no runs/judge_best3 file yet"))
    return out


# ----------------------------------------------------------------------------------------------- engine checks
def machine() -> str:
    import os
    import platform
    return f"measured on {platform.node()} ({os.cpu_count()} logical CPUs, OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')})"


def engine_checks(dec: Decisions, recs, paraphrases, overhead_ms: float = 150.0) -> list[dict]:
    """Determinism, overhead and paraphrase flip rate of the shipped demo router (RouterEngine.route)."""
    from llm_router.serve.engine import RouterEngine
    eng = RouterEngine()
    eng.route("warm-up question about the travel policy", "balanced")
    S = []
    ids = list(dec.ids[:40])
    ms, same = [], 0
    for pid in ids:
        t = recs[pid]["user"]
        r1, r2 = eng.route(t, "balanced"), eng.route(t, "balanced")
        same += r1.arm == r2.arm
        ms += [r1.route_ms, r2.route_ms]
    S.append(check("determinism: same input, same choice", same == len(ids), f"{same}/{len(ids)}", "balanced mode, routed twice"))
    S.append(check(f"router overhead p95 < {overhead_ms:.0f} ms (engine, end to end incl. embedding)", bool(np.quantile(ms, 0.95) < overhead_ms),
                   round(float(np.quantile(ms, 0.95)), 1), f"median {np.median(ms):.1f} ms; {machine()}"))
    if paraphrases and Path(paraphrases).exists():
        rows = list(read_jsonl(paraphrases))
        for m in [k for k, c in eng.modes.items() if c.kind != "depth"]:
            flips, tot, ex = 0, 0, []
            for r in rows:
                base = eng.route(r["original"], m).arm
                for p in r["paraphrases"]:
                    tot += 1
                    arm = eng.route(p, m).arm
                    if arm != base:
                        flips += 1
                        ex.append(f"{r['prompt_id']}: {base}->{arm}")
            S.append(check(f"paraphrase flip rate < 20% [{m}]", bool(flips / max(tot, 1) < 0.20), round(flips / max(tot, 1), 3),
                           f"{tot} paraphrases of {len(rows)} questions; e.g. " + "; ".join(ex[:3])))
    else:
        S.append(check("paraphrase flip rate", None, None, "no paraphrase file"))
    return S


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--quality", choices=["auto", "judge"], default="auto")
    ap.add_argument("--train-ids", help="file of training prompt ids (overlap check; density fallback)")
    ap.add_argument("--engine", action="store_true", help="also check the shipped demo router (determinism, overhead, paraphrases)")
    ap.add_argument("--paraphrases", default=str(ROOT / "data" / "paraphrases_agent.jsonl"))
    ap.add_argument("--best3")
    ap.add_argument("--drop-near-dups", action="store_true", help="drop questions with cos >= 0.95 to a --train-ids prompt")
    ap.add_argument("--overhead-ms", type=float, default=150.0, help="router overhead budget (p95), machine-dependent")
    ap.add_argument("--reference", help="decisions.jsonl of a reference router on the same questions (paired loss slices)")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--label", default="", help="evidence label printed at the top, e.g. 'development CV, includes the original test items'")
    a = ap.parse_args()
    t0 = time.time()
    rows = list(read_jsonl(a.decisions))
    if a.quality == "judge":
        rows = [r for r in rows if r.get("judge_q")]
    if a.drop_near_dups:
        assert a.train_ids, "--drop-near-dups needs --train-ids"
        tr = [l.strip() for l in open(a.train_ids, encoding="utf-8") if l.strip()]
        rec_all = load_records({r["prompt_id"] for r in rows} | set(tr))
        trk = [i for i in tr if i in rec_all]
        Xtr = emb_ids(trk, rec_all)
        Xte = emb_ids([r["prompt_id"] for r in rows], rec_all)
        mx = np.concatenate([(Xte[s:s + 512] @ Xtr.T).max(1) for s in range(0, len(rows), 512)])
        print(f"dropping {int((mx >= 0.95).sum())} of {len(rows)} questions that near-duplicate training (cos >= 0.95)")
        rows = [r for r, m in zip(rows, mx) if m < 0.95]
    dec = Decisions(rows, a.quality)
    recs = load_records(set(dec.ids))
    graders = [recs.get(i, {}).get("grader", "?") for i in dec.ids]
    tau = default_tau(graders) if a.quality == "auto" else np.full(len(dec.ids), 0.8)
    out = OUT_ROOT / a.name
    out.mkdir(parents=True, exist_ok=True)
    from llm_router.arms import load_pool
    pool = load_pool(arm_ids=dec.arms)
    params = [pool.models[pool.arm(x).model].params_b for x in dec.arms]

    def emb_fn(texts):  # texts are recs[...]["user"]; embed via the per-prompt cache when ids are known
        from llm_router.features import get_embedder
        return get_embedder("BAAI/bge-small-en-v1.5", "fastembed").encode(texts)

    # ---- sanity first (it may fill in density)
    S = sanity(dec, recs, tau, a, emb_fn)
    if a.engine:
        S += engine_checks(dec, recs, a.paraphrases, a.overhead_ms)

    # ---- ratios per mode
    R = {m: ratios(dec.Q, dec.L, dec.choice[m], dec.arms, params, tau=tau, strata=dec.use_case, B=1000) for m in dec.modes}
    for k, x in enumerate(dec.arms):  # reference lines: always one arm
        R[f"always_{x}"] = ratios(dec.Q, dec.L, np.full(len(dec.ids), k), dec.arms, params, tau=tau, strata=dec.use_case, B=200)
    (out / "ratios.json").write_text(json.dumps(R, indent=1, default=float))

    # ---- slices
    ptoks = np.array([len((recs.get(i, {}).get("system", "") + " " + recs.get(i, {}).get("user", "")).split()) for i in dec.ids], float)
    slice_vars = {"use_case": dec.use_case, "source": dec.source,
                  "density_tercile": terciles(dec.density, ("sparse", "mid", "dense")),
                  "length_tercile": terciles(ptoks, ("short", "mid", "long"))}
    rng = np.random.default_rng(0)
    tests, arrays = [], {}
    PQ = {m: per_question(dec, tau, m) for m in dec.modes}
    n = len(dec.ids)
    ar = np.arange(n)
    # (a) paired: router vs a reference router on the same questions (where does the router LOSE?)
    ref = None
    if a.reference:
        rr = {r["prompt_id"]: r for r in read_jsonl(a.reference)}
        missing = [i for i in dec.ids if i not in rr]
        assert not missing, f"reference lacks {len(missing)} questions"
        ref = Decisions([rr[i] for i in dec.ids], a.quality)
        lams = mode_lams()
        Qz = np.where(np.isfinite(dec.Q), dec.Q, 0.0)
        for m in dec.modes:
            if m not in ref.modes:
                continue
            c, cr = dec.choice[m], ref.choice[m]
            qd = Qz[ar, cr] - Qz[ar, c]                    # > 0: router answers worse
            ld = dec.L[ar, c] - dec.L[ar, cr]              # > 0: router slower
            lam = lams.get(m, 0.0146)
            arrays[("paired", m, "quality_loss")] = qd
            arrays[("paired", m, "utility_loss")] = qd + lam * ld   # the mode's own quality-per-second trade-off
            sv = dict(slice_vars, chosen_arm=np.array(dec.arms)[c], swap=swap_labels(dec, ref, m))
            for var, vals in sv.items():
                for v in np.unique(vals):
                    inside = vals == v
                    if v in ("n/a", "same") or inside.sum() < 15:
                        continue
                    for met in ("quality_loss", "utility_loss"):
                        arr = arrays[("paired", m, met)]
                        d, ci, p = one_sample(arr[inside], a.B, rng)
                        tests.append({"kind": "paired", "mode": m, "slice": var, "value": str(v), "n": int(inside.sum()),
                                      "metric": met, "mean_inside": d,
                                      "mean_outside": float(arr[~inside].mean()) if (~inside).any() else float("nan"),
                                      "diff": d, "ci": ci, "p": p})
    # (b) absolute: slice vs rest of the router's own regret (a difficulty map: high for every router on hard slices)
    for m in dec.modes:
        pq = PQ[m]
        sv = dict(slice_vars, chosen_arm=np.array(dec.arms)[dec.choice[m]])
        for var, vals in sv.items():
            for v in np.unique(vals):
                inside = vals == v
                if v == "n/a" or inside.sum() < 15 or (~inside).sum() < 15:
                    continue
                for met in METRICS:
                    if var == "chosen_arm" and met == "latency_waste_s":
                        continue  # tautological: a heavier choice is always slower
                    arrays[("absolute", m, met)] = pq[met]
                    d, ci, p = slice_test(pq[met], inside, a.B, rng)
                    tests.append({"kind": "absolute", "mode": m, "slice": var, "value": str(v), "n": int(inside.sum()), "metric": met,
                                  "mean_inside": float(pq[met][inside].mean()), "mean_outside": float(pq[met][~inside].mean()),
                                  "diff": d, "ci": ci, "p": p})
    for kind in ("paired", "absolute"):
        for met in sorted(set(t["metric"] for t in tests if t["kind"] == kind)):
            idx = [i for i, t in enumerate(tests) if t["metric"] == met and t["kind"] == kind]
            for i, pa in zip(idx, holm(np.array([tests[i]["p"] for i in idx]))):
                tests[i]["p_holm"] = float(pa)
                tests[i]["flag"] = bool(pa < 0.05 and tests[i]["diff"] > 0)
    with open(out / "slices.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "mode", "slice", "value", "n", "metric", "mean_inside", "mean_outside", "diff", "ci_lo", "ci_hi", "p", "p_holm", "flag"])
        for t in tests:
            w.writerow([t["kind"], t["mode"], t["slice"], t["value"], t["n"], t["metric"], f"{t['mean_inside']:.4f}", f"{t['mean_outside']:.4f}",
                        f"{t['diff']:+.4f}", f"{t['ci'][0]:+.4f}", f"{t['ci'][1]:+.4f}", f"{t['p']:.4g}", f"{t['p_holm']:.4g}", t["flag"]])
    flagged = sorted([t for t in tests if t.get("flag")], key=lambda t: (t["kind"] != "paired", t["p_holm"]))
    (out / "flagged.json").write_text(json.dumps(flagged, indent=1, default=float))

    # ---- samples from flagged slices (paired first) for the agent pattern write-up
    ans = load_answers(set(dec.ids), dec.arms)
    samples, seen = [], set()
    for t in flagged:
        key = (t["mode"], t["slice"], t["value"])
        if key in seen or len(seen) >= 16:
            continue
        seen.add(key)
        m = t["mode"]
        if t["slice"] == "swap":
            vals = swap_labels(dec, ref, m)
        else:
            vals = slice_vars.get(t["slice"], np.array(dec.arms)[dec.choice[m]])
        idx = np.flatnonzero(vals == t["value"])
        met = arrays[(t["kind"], m, t["metric"])][idx]
        for i in idx[np.argsort(-met)][:10]:
            pid = dec.ids[i]
            r = recs.get(pid, {})
            samples.append({"slice": f"{t['kind']}:{m}/{t['slice']}={t['value']} ({t['metric']} {t['diff']:+.3f}, n={t['n']})",
                            "prompt_id": pid, "reference_chosen": None if ref is None else ref.arms[ref.choice[m][i]],
                            "use_case": dec.use_case[i], "source": dec.source[i], "grader": r.get("grader"),
                            "system": r.get("system", "")[:400], "question": r.get("user", "")[:1500],
                            "gold": str(r.get("gold", ""))[:600],
                            "chosen": dec.arms[dec.choice[m][i]], "target": dec.arms[PQ[m]["target"][i]],
                            "answers": {x: {"text": (ans.get((pid, x), {}).get("text") or "")[:700],
                                            "score": None if not np.isfinite(dec.Q[i, k]) else float(dec.Q[i, k]),
                                            "pred_q": None if dec.P is None else round(float(dec.P[i, k]), 3),
                                            "latency_s": round(float(dec.L[i, k]), 1)} for k, x in enumerate(dec.arms)}})
    write_jsonl(out / "flagged_samples.jsonl", samples)

    # ---- outcome classes
    classes = {m: dict(Counter(PQ[m]["class"])) for m in dec.modes}
    (out / "sanity.json").write_text(json.dumps(S, indent=1, default=float))
    write_summary(out, a, dec, R, classes, flagged, S, tests)
    print(f"{a.name}: {len(dec.ids)} questions, {len(tests)} slice tests, {len(flagged)} flagged, "
          f"{sum(s['status'] == 'FAIL' for s in S)} sanity failures ({time.time() - t0:.0f}s) -> {out}")


def fmt(r, k):
    v = r[k]
    return f"{v['value']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]"


def write_summary(out, a, dec, R, classes, flagged, S, tests):
    n = len(dec.ids)
    L = [f"# Evaluation framework: {a.name}", ""]
    if a.label:
        L += [f"**Evidence: {a.label}.**", ""]
    L += [f"{n} questions, {len(dec.arms)} models, quality = {'agent judge' if a.quality == 'judge' else 'auto-graders'}; "
          f"source: {a.decisions}", "",
          "## Routing ratios (src/llm_router/eval/ratios.py; ratios of sums, 95% bootstrap CI stratified by use case)", "",
          "- R1 `quality_vs_heavy`: routed quality / always-heaviest quality (> 1 beats the heaviest model)",
          "- R2 `quality_vs_target`: routed quality / quality of the cheapest satisfactory model per question",
          "- R3 `latency_vs_target`: routed latency / latency of that cheapest satisfactory model (1 = no wasted time)", "",
          "| policy | R1 quality vs heaviest | quality vs best single | R2 quality vs target | R3 latency vs target | latency vs heaviest | routed = target |",
          "|---|---|---|---|---|---|---|"]
    for m, r in R.items():
        L.append(f"| {m} | {fmt(r, 'quality_vs_heavy')} | {fmt(r, 'quality_vs_best')} | {fmt(r, 'quality_vs_target')} | "
                 f"{fmt(r, 'latency_vs_target')} | {fmt(r, 'latency_vs_heavy')} | {r['routed_is_target']:.2f} |")
    r0 = next(iter(R.values()))
    L += ["", f"Heaviest arm {r0['heavy_arm']}, best single arm {r0['best_arm']}; no model satisfactory on "
              f"{r0['share_unsatisfiable']:.0%} of questions; target share: "
              + ", ".join(f"{k} {v:.0%}" for k, v in r0["share_target_is"].items()), "",
          "## Outcome per question (vs the cheapest satisfactory model)", "",
          "| mode | on target | overpaid (as good or better, slower) | underpowered (worse than target) |", "|---|---|---|---|"]
    for m, c in classes.items():
        L.append(f"| {m} | {c.get('on_target', 0) / n:.0%} | {c.get('overpaid', 0) / n:.0%} | {c.get('underpowered', 0) / n:.0%} |")
    paired = [t for t in flagged if t["kind"] == "paired"]
    absol = [t for t in flagged if t["kind"] == "absolute"]
    np_ = sum(t["kind"] == "paired" for t in tests)
    L += ["", f"## Where the router loses to the reference ({a.reference or 'no --reference given'})", "",
          f"Paired per question: reference minus router quality (`quality_loss`), and the same plus the mode's lam x extra "
          f"seconds (`utility_loss`). Flagged when the slice mean is > 0 at Holm-corrected p < 0.05 ({np_} tests). "
          f"`swap` slices are the questions where the two routers chose differently (reference->router).", ""]
    if paired:
        L += ["| mode | slice | n | metric | mean loss [95% CI] | p (Holm) |", "|---|---|---|---|---|---|"]
        for t in paired[:40]:
            L.append(f"| {t['mode']} | {t['slice']}={t['value']} | {t['n']} | {t['metric']} | {t['diff']:+.3f} "
                     f"[{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] | {t['p_holm']:.3g} |")
    else:
        L.append("None flagged." if a.reference else "Not run.")
    L += ["", f"## Difficulty map: slices where the router's own regret is higher than elsewhere ({len(tests) - np_} tests)", "",
          "Regret vs the oracle and vs the cheapest satisfactory model, and latency wasted vs that model; slice mean minus "
          "the rest, Holm-corrected. Hard slices show up here for every router; compare routers on the paired table above.", ""]
    if absol:
        L += ["| mode | slice | n | metric | inside | outside | diff [95% CI] | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
        for t in absol[:30]:
            L.append(f"| {t['mode']} | {t['slice']}={t['value']} | {t['n']} | {t['metric']} | {t['mean_inside']:.3f} | "
                     f"{t['mean_outside']:.3f} | {t['diff']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] | {t['p_holm']:.3g} |")
    else:
        L.append("None.")
    L += ["", "Plain-language patterns for these slices: patterns.md (written by an agent from flagged_samples.jsonl).", "",
          "## Sanity checks", "", "| check | status | value | detail |", "|---|---|---|---|"]
    for s in S:
        L.append(f"| {s['check']} | {s['status']} | {json.dumps(s['value'], default=float)[:120]} | {s['detail'][:300]} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "sanity.md").write_text("\n".join(["# Sanity checks: " + a.name, ""] + L[L.index("## Sanity checks") + 2:]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
