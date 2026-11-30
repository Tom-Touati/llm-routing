"""Balanced mode: the quality guard and the unseen-dataset loss, selected by leave-one-dataset-out (pre-declared in
reports/balanced_tradeoff/decision.md before this was run).

  python scripts/balanced_lodo.py   -> reports/balanced_tradeoff/lodo.{json,md}

Variants: (a) the hybrid + guard; (b) as (a), questions flagged unfamiliar decided by (c); (c) the old per-second rule +
guard; (d) the old per-second rule (reference). Selection: leave one dataset out over waves 1-3 (router trained on the
other datasets), paired differences against (d) pooled, bootstrap stratified by dataset; pick the fastest variant not
significantly below (d) whose one-sided 95% lower bound is above -0.005. Confirmation: the never-used datasets (router
trained on waves 1-3) and the fresh test (router trained on its training split); ship the pick only if neither shows a
significant loss against (d), otherwise (c).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from llm_router.arms import load_pool
from llm_router.build import EMBEDDER
from llm_router.corpus import ARMS, Corpus
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.io_utils import repo_path
from llm_router.novelty import LocalDensity
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency
from llm_router.routers.base import QualityRouter

OUT = repo_path("reports", "balanced_tradeoff")
OLD_LAM = 0.017282428307108643
GUARD = 0.10
CFG = {"a": ModeConfig("balanced", "tradeoff", time_curve="log_ratio", per_doubling=0.08, lam=0.02, beyond_s=15.0, max_gap=GUARD),
       "c": ModeConfig("balanced", "tradeoff", lam=OLD_LAM, max_gap=GUARD),
       "d": ModeConfig("balanced", "tradeoff", lam=OLD_LAM)}
NAMES = {"a": "(a) hybrid + guard", "b": "(b) hybrid + guard, unfamiliar by (c)", "c": "(c) per-second + guard",
         "d": "(d) per-second (reference)"}
MAX_DROP, ALPHA = -0.005, 0.05


def route(proto, tr, te, pool, seed=0):
    """Choices of every variant on `te` with the router trained on `tr`, plus realised quality and seconds."""
    pred = proto.clone().fit(tr).predict(te)
    arms = list(te.arm_ids)
    mask = arm_mask(ModeConfig("x", "tradeoff"), arms, [pool.arm(a).deep_capable for a in arms])
    lat_hat = predicted_latency(pool, arms, te.prompt_tokens, pred.tokens)
    T = np.asarray(te.T, float)
    lat_real = predicted_latency(pool, arms, te.prompt_tokens, np.where(np.isfinite(T), T, pred.tokens))
    va = np.random.default_rng(seed).random(len(tr)) < 0.18             # the shipped gate rule: 10% of familiar flagged
    thr = LocalDensity(5).fit(tr.emb[~va]).threshold(tr.emb[va], 0.10)
    flagged = LocalDensity(5).fit(tr.emb).score(te.emb) > thr
    ch = {k: np.asarray(decide(c, pred, lat_hat, mask), int) for k, c in CFG.items()}
    ch["b"] = np.where(flagged, ch["c"], ch["a"])
    rows = np.arange(len(te))
    Q = np.nan_to_num(np.asarray(te.Q, float))
    return {k: {"q": Q[rows, v], "t": lat_real[rows, v], "arm": v} for k, v in ch.items()}, flagged


def summarise(parts: list[dict], strata: np.ndarray, arms: list[str]) -> dict:
    cat = {k: {f: np.concatenate([p[k][f] for p in parts]) for f in ("q", "t", "arm")} for k in NAMES}
    W = stratified_bootstrap_weights(strata, B=1000, seed=0)
    out = {}
    for k in NAMES:
        q, t, a = cat[k]["q"], cat[k]["t"], cat[k]["arm"]
        r = {"quality": float(q.mean()), "seconds": float(t.mean()), "p90_seconds": float(np.quantile(t, 0.9)),
             "mix": {arm: float((a == i).mean()) for i, arm in enumerate(arms)}}
        if k != "d":
            d = q - cat["d"]["q"]
            b = (W @ d) / W.sum(1)
            r.update(diff=float(d.mean()), ci=[float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                     lower95=float(np.quantile(b, .05)), p=float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))))
        out[k] = r
    return out


def passes(r) -> bool:
    return r.get("p", 1.0) >= ALPHA or r.get("diff", 0.0) >= 0 if "diff" in r else True


def main():
    pool = load_pool(arm_ids=ARMS)
    art = Path(os.environ.get("LLMR_ARTIFACT_DIR", repo_path("artifacts", "router")))
    proto = QualityRouter.load(art / "router.pkl")
    proto = type(proto)(n_clusters=proto.n_clusters, smoothing=proto.smoothing)
    emb = (EMBEDDER["name"], EMBEDDER["backend"])
    corpus = Corpus.load(pool, ARMS, emb)
    full = corpus.all()
    src = np.asarray(full.source)
    parts, strata, per_ds, flagged_share = [], [], {}, {}
    for ds in sorted(set(src)):
        te_idx, tr_idx = np.flatnonzero(src == ds), np.flatnonzero(src != ds)
        r, fl = route(proto, full.subset(tr_idx), full.subset(te_idx), pool)
        parts.append(r)
        strata.append(np.full(len(te_idx), ds))
        per_ds[ds] = {"n": int(len(te_idx)), **{k: float((r[k]["q"] - r["d"]["q"]).mean()) for k in "abc"},
                      "seconds": {k: float(r[k]["t"].mean()) for k in NAMES}}
        flagged_share[ds] = float(fl.mean())
        print(ds, len(te_idx), {k: round(v, 4) for k, v in per_ds[ds].items() if k in "abc"}, f"flagged {fl.mean():.0%}", flush=True)
    lodo = summarise(parts, np.concatenate(strata), ARMS)
    ok = [k for k in "abcd" if k == "d" or (passes(lodo[k]) and lodo[k]["lower95"] > MAX_DROP)]
    pick = min(ok, key=lambda k: lodo[k]["seconds"])

    confirm = {}
    ood = Corpus.reserve_ood(pool, ARMS, emb)
    ood = ood.subset(np.flatnonzero((ood.emb @ full.emb.T).max(1) < 0.95))
    ftr, fte = corpus.holdout("fresh")
    fte = fte.subset(np.flatnonzero((fte.emb @ ftr.emb.T).max(1) < 0.95))
    for name, tr, te, strat in (("never-used datasets", full, ood, np.asarray(ood.source)),
                                ("fresh test", ftr, fte, np.asarray(fte.use_case))):
        r, fl = route(proto, tr, te, pool)
        confirm[name] = {"n": int(len(te)), "flagged": float(fl.mean()), **summarise([r], strat, ARMS)}
    loses = {n: (c[pick].get("p", 1.0) < ALPHA and c[pick].get("diff", 0.0) < 0) if pick != "d" else False
             for n, c in confirm.items()}
    ship = pick if not any(loses.values()) else "c"
    res = {"pre_declared": "reports/balanced_tradeoff/decision.md", "lodo": lodo, "per_dataset": per_ds,
           "flagged_share": flagged_share, "eligible": ok, "pick": pick, "confirm": confirm, "confirm_loss": loses,
           "ship": ship}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lodo.json").write_text(json.dumps(res, indent=2))

    star = lambda r: "" if "p" not in r else "**" if r["p"] < 0.01 else "*" if r["p"] < 0.05 else ""
    def rows(tab):
        L = ["| variant | quality | vs (d) | one-sided 95% bound | mean s | p90 s | 4B / 0.6B |", "|---|---|---|---|---|---|---|"]
        for k in "abcd":
            r = tab[k]
            d = f"{r['diff']:+.4f}{star(r)} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]" if "diff" in r else ""
            lb = f"{r['lower95']:+.4f}" if "lower95" in r else ""
            L.append(f"| {NAMES[k]} | {r['quality']:.4f} | {d} | {lb} | {r['seconds']:.1f} | {r['p90_seconds']:.1f} | "
                     f"{r['mix']['qwen3-4b']:.0%} / {r['mix']['qwen3-0.6b']:.0%} |")
        return L
    n_lodo = sum(v["n"] for v in per_ds.values())
    L = ["# Balanced: quality guard and unseen datasets, leave one dataset out", "",
         f"Pre-declared in decision.md before running. Leave one dataset out over {len(per_ds)} waves 1-3 datasets "
         f"({n_lodo:,} questions); the router trained on the other datasets each time. Realised quality and "
         "reference-CPU seconds; paired differences against (d), bootstrap stratified by dataset (* p < 0.05, ** p < 0.01).", ""]
    L += rows(lodo)
    L += ["", f"Eligible under the rule (not significantly below (d), one-sided bound above {MAX_DROP}): "
          f"{', '.join(NAMES[k] for k in ok)}. **Pick: {NAMES[pick]}.**", ""]
    for name, c in confirm.items():
        L += [f"## Confirmation: {name} (n = {c['n']:,}; {c['flagged']:.0%} flagged unfamiliar)", ""] + rows(c) + [""]
    L += [f"**Ship: {NAMES[ship]}**" + (" (the pick)" if ship == pick else " (the pick lost on a confirmation set)"), "",
          "## Per held-out dataset (difference against (d))", "",
          "| dataset | n | flagged | (a) | (b) | (c) |", "|---|---|---|---|---|---|"]
    L += [f"| {ds} | {v['n']} | {flagged_share[ds]:.0%} | {v['a']:+.3f} | {v['b']:+.3f} | {v['c']:+.3f} |" for ds, v in per_ds.items()]
    (OUT / "lodo.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
