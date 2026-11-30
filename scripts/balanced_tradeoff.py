"""Balanced mode's exchange rate: seconds (shipped: q - lam * seconds) vs normalised time (q - k * log2(slowdown)).

  python scripts/balanced_tradeoff.py [--heldout] [--fresh]   -> reports/balanced_tradeoff/results{,_heldout,_fresh}.{json,md}

Validation (default): the artifact's validation predictions (artifacts/router/calib.npz: the router trained on the inner
training split, predicting the inner validation split; no test data). --heldout adds the seven never-used datasets,
with the shipped router family trained on every labelled question. For the shipped per-second setting, a grid of
per-second rates, k = quality given up per doubling of the wait, and the exploratory hybrid (k per doubling plus a
per-second cost beyond 15 s): which models balanced uses, realised quality, realised reference-CPU seconds (mean, p90,
geometric mean), the slowdown against the fastest model, and paired bootstrap differences against the shipped setting.

Rule for k, stated before looking at the table (the user chooses which setting ships; build.Recipe.balanced): the
user's judgment from the demo, "+0.10 predicted quality and 5 points less hallucination risk are not worth 2.66x the
wait (11.8 s -> 31.4 s)", with the shipped hallucination weight (1.0): k > (0.10 + 0.05) / log2(2.66) = 0.106, so
k = 0.11, the smallest 0.01 step above it. Ignoring the risk difference, k > 0.07. The realistic-conversations round
checks the candidates on real messages.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from llm_router.arms import load_pool
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.io_utils import repo_path
from llm_router.policy import ModeConfig, Prediction, arm_mask, decide, predicted_latency, slowdown

OUT = repo_path("reports", "balanced_tradeoff")
GRID = [0.03, 0.05, 0.07, 0.09, 0.10, 0.11, 0.13, 0.15, 0.2, 0.3]
LAMS = [0.005, 0.01, 0.0173, 0.025, 0.03, 0.04, 0.06, 0.1]
# exploratory hybrid: the log rule plus a linear cost for every reference second beyond 15 s
HYBRID = [(k, l, 15.0) for k in (0.08, 0.10) for l in (0.01, 0.02)] + [(0.08, 0.02, 20.0)]   # 20 s: post hoc, from the
                                                                                            # research (docs/tradeoff_calibration.md)
STATED = {"gain": 0.10, "risk_gain": 0.05, "halluc_weight": 1.0, "slowdown": 31.4 / 11.8}


def stated_k() -> float:
    need = (STATED["gain"] + STATED["halluc_weight"] * STATED["risk_gain"]) / np.log2(STATED["slowdown"])
    return float(np.ceil(need * 100 + 1e-9) / 100)


def hybrid_choice(q, lat, mask, k, lam_abs, knee_s):
    """The hybrid written out by hand, to check the shipped implementation (policy.utility) against it."""
    u = q - k * np.log2(slowdown(lat)) - lam_abs * np.maximum(0.0, lat - knee_s)
    u = np.where(mask[None, :], u, -np.inf) - 1e-9 * lat
    return np.argmax(u, axis=1)


def candidates(meta) -> dict[str, ModeConfig]:
    shipped_cfg = meta["modes"]["balanced"]
    configs = {f"shipped (lam = {shipped_cfg.get('lam', 0):.4f} per second)": ModeConfig(**shipped_cfg)}
    configs.update({f"k = {k:.2f} per doubling": ModeConfig("balanced", "tradeoff", time_curve="log_ratio", per_doubling=k)
                    for k in GRID})
    configs.update({f"lam = {l:.4f} per second": ModeConfig("balanced", "tradeoff", lam=l) for l in LAMS})
    configs.update({f"exploratory hybrid: k = {k:.2f} per doubling + {l:.2f} per second beyond {t0:.0f} s":
                    ModeConfig("balanced", "tradeoff", time_curve="log_ratio", per_doubling=k, lam=l, beyond_s=t0)
                    for k, l, t0 in HYBRID})
    return configs


def evaluate(meta, pred, lat_hat, lat_real, Q, arms, mask, strata) -> dict:
    """Every candidate's choices (decided on predicted seconds), scored on realised quality and realised seconds."""
    rows = np.arange(len(Q))
    for k, l, t0 in HYBRID:
        cfg = ModeConfig("balanced", "tradeoff", time_curve="log_ratio", per_doubling=k, lam=l, beyond_s=t0)
        assert (np.asarray(decide(cfg, pred, lat_hat, mask)) == hybrid_choice(pred.q, lat_hat, mask, k, l, t0)).all()
    choices = [(n, np.asarray(decide(c, pred, lat_hat, mask), int)) for n, c in candidates(meta).items()]
    choices += [(f"always {a}", np.full(len(Q), i)) for i, a in enumerate(arms) if mask[i]]
    W = stratified_bootstrap_weights(np.asarray(strata), B=1000, seed=0)
    base, out = None, {}
    for name, ch in choices:
        q, t = Q[rows, ch], lat_real[rows, ch]
        slow = lat_real[rows, ch] / lat_real[:, mask].min(1)
        r = {"mix": {a: float((ch == i).mean()) for i, a in enumerate(arms)}, "quality": float(q.mean()),
             "seconds": float(t.mean()), "p90_seconds": float(np.quantile(t, 0.9)), "mean_slowdown": float(slow.mean()),
             "gmean_seconds": float(np.exp(np.mean(np.log(np.maximum(t, 1e-3))))),
             "gmean_slowdown": float(np.exp(np.mean(np.log(slow))))}
        if base is None:
            base = (q, t)
        else:
            dq, dt = (W @ (q - base[0])) / W.sum(1), (W @ (t - base[1])) / W.sum(1)
            r.update({"d_quality": float((q - base[0]).mean()),
                      "d_quality_ci": [float(np.quantile(dq, .025)), float(np.quantile(dq, .975))],
                      "p_quality": float(min(1.0, 2 * min((dq <= 0).mean(), (dq >= 0).mean()))),
                      "d_seconds": float((t - base[1]).mean()),
                      "d_seconds_ci": [float(np.quantile(dt, .025)), float(np.quantile(dt, .975))]})
        out[name] = r
    return out


def table(res, arms, mask) -> list[str]:
    star = lambda p: "**" if p < 0.01 else "*" if p < 0.05 else ""
    L = ["| setting | quality | vs shipped | seconds | vs shipped | p90 s | geometric-mean s | geometric-mean slowdown | "
         + " | ".join(a for i, a in enumerate(arms) if mask[i]) + " |",
         "|---|---|---|---|---|---|---|---|" + "---|" * int(mask.sum())]
    for name, r in res["settings"].items():
        dq = (f"{r['d_quality']:+.3f}{star(r['p_quality'])}" if "d_quality" in r else "")
        ds = (f"{r['d_seconds']:+.1f}" if "d_seconds" in r else "")
        mark = "**" if name.startswith(f"k = {res['stated_k']:.2f}") else ""
        L.append(f"| {mark}{name}{mark} | {r['quality']:.3f} | {dq} | {r['seconds']:.1f} | {ds} | {r['p90_seconds']:.1f} | "
                 f"{r['gmean_seconds']:.1f} | {r['gmean_slowdown']:.2f}x | "
                 + " | ".join(f"{r['mix'][a]:.0%}" for i, a in enumerate(arms) if mask[i]) + " |")
    return L


def validation(art, meta) -> tuple[dict, list[str]]:
    z = np.load(art / "calib.npz")
    arms = [str(a) for a in z["arm_ids"]]
    pool = load_pool(arm_ids=arms)
    pred = Prediction(q=z["q_hat"].astype(float), tokens=z["tok_hat"].astype(float))
    pt = z["prompt_tokens"].astype(float)
    Q, T = np.nan_to_num(z["Q"].astype(float)), z["T"].astype(float)
    lat_hat = predicted_latency(pool, arms, pt, pred.tokens)
    lat_real = predicted_latency(pool, arms, pt, np.where(np.isfinite(T), T, pred.tokens))
    mask = arm_mask(ModeConfig("x", "tradeoff"), arms, [pool.arm(a).deep_capable for a in arms])
    res = {"n": int(len(Q)), "stated_k": stated_k(), "stated": STATED,
           "settings": evaluate(meta, pred, lat_hat, lat_real, Q, arms, mask, np.zeros(len(Q)))}
    L = ["# Balanced mode: seconds vs normalised time", "",
         f"Validation predictions of the shipped artifact (n = {res['n']:,}; router trained on the inner training split). "
         "Normalised time: each model's time over the fastest model's time for the same question; balanced gives up at "
         "most k quality for each doubling of it (q - k log2 slowdown), which makes the same choices on any machine speed. "
         "Realised quality and reference-CPU seconds; differences against the shipped setting with 95% paired bootstrap "
         "intervals (* p < 0.05, ** p < 0.01). Without the hallucination penalty (not stored with the validation "
         "predictions). Held-out check on the never-used datasets: results_heldout.md.", "",
         f"Rule stated before looking: k = {res['stated_k']:.2f} (from the user's demo judgment: +0.10 quality and 5 points "
         "less hallucination risk are not worth 2.66x the wait).", ""]
    return res, L + table(res, arms, mask)


def heldout(art, meta, which: str = "never-used") -> tuple[dict, list[str]]:
    """never-used: the seven never-used datasets, the shipped router family trained on every labelled question
    (waves 1-3). fresh: the fresh test, the router trained on its training split (wave 1 + second-wave train)."""
    from llm_router.build import EMBEDDER
    from llm_router.corpus import ARMS, Corpus
    from llm_router.routers.base import QualityRouter
    pool = load_pool(arm_ids=ARMS)
    proto = QualityRouter.load(art / "router.pkl")
    proto = type(proto)(n_clusters=proto.n_clusters, smoothing=proto.smoothing)
    emb = (EMBEDDER["name"], EMBEDDER["backend"])
    corpus = Corpus.load(pool, ARMS, emb)
    if which == "fresh":
        bench, ood = corpus.holdout("fresh")
    else:
        bench, ood = corpus.all(), Corpus.reserve_ood(pool, ARMS, emb)
    ood = ood.subset(np.flatnonzero((ood.emb @ bench.emb.T).max(1) < 0.95))
    pred = proto.fit(bench).predict(ood)
    arms = list(ood.arm_ids)
    lat_hat = predicted_latency(pool, arms, ood.prompt_tokens, pred.tokens)
    T = np.asarray(ood.T, float)
    lat_real = predicted_latency(pool, arms, ood.prompt_tokens, np.where(np.isfinite(T), T, pred.tokens))
    mask = arm_mask(ModeConfig("x", "tradeoff"), arms, [pool.arm(a).deep_capable for a in arms])
    Q = np.nan_to_num(np.asarray(ood.Q, float))
    strata = np.asarray(ood.use_case if which == "fresh" else ood.source)
    res = {"n": int(len(ood)), "stated_k": stated_k(), "stated": STATED,
           "settings": evaluate(meta, pred, lat_hat, lat_real, Q, arms, mask, strata)}
    if which == "fresh":
        L = ["# Balanced mode on the fresh test (held out)", "",
             f"{res['n']:,} fresh-test questions (near-duplicates of training questions removed); the shipped router family "
             "trained on the fresh test's training split. Same candidates and measures as results.md; bootstrap "
             "stratified by use case (* p < 0.05, ** p < 0.01). Without the hallucination penalty.", ""]
    else:
        L = ["# Balanced mode on the never-used datasets (held out)", "",
             f"{res['n']:,} questions from the seven never-used datasets (near-duplicates of labelled questions removed); the "
             "shipped router family trained on every labelled question (waves 1-3). Same candidates and measures as "
             "results.md; bootstrap stratified by dataset (* p < 0.05, ** p < 0.01). Without the hallucination penalty.", ""]
    return res, L + table(res, arms, mask)


def main():
    art = Path(os.environ.get("LLMR_ARTIFACT_DIR", repo_path("artifacts", "router")))
    meta = json.loads((art / "router.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    parts = ([("results", validation)] + ([("results_heldout", heldout)] if "--heldout" in sys.argv else [])
             + ([("results_fresh", lambda a, m: heldout(a, m, "fresh"))] if "--fresh" in sys.argv else []))
    for stem, fn in parts:
        res, L = fn(art, meta)
        (OUT / f"{stem}.json").write_text(json.dumps(res, indent=2))
        (OUT / f"{stem}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
