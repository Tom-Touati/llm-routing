"""Second round of the balanced leave-one-dataset-out selection (same rule as round 1, scripts/balanced_lodo.py), now
with the hallucination penalty, so that its weight can differ between variants. Adds two variants from the
decision-algorithm research (docs/decision_algorithm.md on branch claude/decision-algorithm-d17157).

  python scripts/balanced_lodo2.py --jobs <datasets,@never-used,@fresh> [--parts DIR]   (one worker; parallel)
  python scripts/balanced_lodo2.py --merge [--parts DIR]   -> reports/balanced_tradeoff/lodo2.{json,md}

Variants (decision quality = predicted quality - mu x hallucination risk, risk models refitted in every fold as the build
does): (a) hybrid + guard, mu = 1; (b) as (a), questions flagged unfamiliar decided by (c); (c) per-second + guard, mu = 1;
(d) per-second, mu = 1 (the old shipped balanced; reference); (e) per-second, mu = 0; (f) 0.0186 per second, mu = 0.
Rule: pick the fastest variant not significantly below (d) whose one-sided 95% lower bound is above -0.005; confirm
on the never-used datasets and the fresh test (ship the pick only if neither shows a significant loss against (d),
otherwise (c)).
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from llm_router.arms import load_pool
from llm_router.build import EMBEDDER, risk_model
from llm_router.corpus import ARMS, Corpus, annotations
from llm_router.eval.stats import stratified_bootstrap_weights
from llm_router.io_utils import repo_path
from llm_router.novelty import LocalDensity
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency
from llm_router.routers.base import QualityRouter

OUT = repo_path("reports", "balanced_tradeoff")
OLD_LAM = 0.017282428307108643
CFG = {"a": (ModeConfig("balanced", "tradeoff", time_curve="log_ratio", per_doubling=0.08, lam=0.02, beyond_s=15.0, max_gap=0.10), 1.0),
       "c": (ModeConfig("balanced", "tradeoff", lam=OLD_LAM, max_gap=0.10), 1.0),
       "d": (ModeConfig("balanced", "tradeoff", lam=OLD_LAM), 1.0),
       "e": (ModeConfig("balanced", "tradeoff", lam=OLD_LAM), 0.0),
       "f": (ModeConfig("balanced", "tradeoff", lam=0.0186), 0.0)}
NAMES = {"a": "(a) hybrid + guard, mu 1", "b": "(b) hybrid + guard, unfamiliar by (c)", "c": "(c) per-second + guard, mu 1",
         "d": "(d) per-second 0.0173, mu 1 (reference: the old shipped)", "e": "(e) per-second 0.0173, mu 0",
         "f": "(f) per-second 0.0186, mu 0"}
ORDER = "abcdef"
MAX_DROP, ALPHA = -0.005, 0.05


def route(proto, tr, H_tr, te, pool, seed=0):
    router = proto.clone().fit(tr)
    pred = router.predict(te)
    A = np.repeat(np.isfinite(H_tr).any(1, keepdims=True).astype(float), len(tr.arm_ids), 1)
    hr = risk_model(router).fit(replace(tr, Q=H_tr, D=None))
    ar = risk_model(router).fit(replace(tr, Q=A, D=None))
    risk = np.clip(hr.predict(te).q, 0, 1) * np.clip(ar.predict(te).q, 0, 1)
    arms = list(te.arm_ids)
    mask = arm_mask(ModeConfig("x", "tradeoff"), arms, [pool.arm(a).deep_capable for a in arms])
    lat_hat = predicted_latency(pool, arms, te.prompt_tokens, pred.tokens)
    T = np.asarray(te.T, float)
    lat_real = predicted_latency(pool, arms, te.prompt_tokens, np.where(np.isfinite(T), T, pred.tokens))
    va = np.random.default_rng(seed).random(len(tr)) < 0.18
    thr = LocalDensity(5).fit(tr.emb[~va]).threshold(tr.emb[va], 0.10)
    flagged = LocalDensity(5).fit(tr.emb).score(te.emb) > thr
    ch = {k: np.asarray(decide(c, replace(pred, q=pred.q - mu * risk), lat_hat, mask), int) for k, (c, mu) in CFG.items()}
    ch["b"] = np.where(flagged, ch["c"], ch["a"])
    rows = np.arange(len(te))
    Q = np.nan_to_num(np.asarray(te.Q, float))
    return {k: {"q": Q[rows, v], "t": lat_real[rows, v], "arm": v} for k, v in ch.items()}, flagged


def summarise(parts, strata, arms):
    cat = {k: {f: np.concatenate([p[k][f] for p in parts]) for f in ("q", "t", "arm")} for k in ORDER}
    W = stratified_bootstrap_weights(strata, B=1000, seed=0)
    out = {}
    for k in ORDER:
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


def eligible(r) -> bool:
    if "diff" not in r:
        return True
    return (r["p"] >= ALPHA or r["diff"] >= 0) and r["lower95"] > MAX_DROP


def _proto(art):
    proto = QualityRouter.load(art / "router.pkl")
    return type(proto)(n_clusters=proto.n_clusters, smoothing=proto.smoothing)


def run_jobs(jobs: list[str], out: Path):
    """Compute and save the listed held-out datasets (or "@never-used" / "@fresh" confirmations), one npz each."""
    pool = load_pool(arm_ids=ARMS)
    art = Path(os.environ.get("LLMR_ARTIFACT_DIR", repo_path("artifacts", "router")))
    proto = _proto(art)
    emb = (EMBEDDER["name"], EMBEDDER["backend"])
    corpus = Corpus.load(pool, ARMS, emb)
    full = corpus.all()
    H = np.asarray(annotations(full)[0], float)
    src = np.asarray(full.source)
    out.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        if job == "@never-used":
            te = Corpus.reserve_ood(pool, ARMS, emb)
            te = te.subset(np.flatnonzero((te.emb @ full.emb.T).max(1) < 0.95))
            tr, Htr, strata = full, H, np.asarray(te.source)
        elif job == "@fresh":
            tr, te = corpus.holdout("fresh")
            te = te.subset(np.flatnonzero((te.emb @ tr.emb.T).max(1) < 0.95))
            Htr, strata = np.asarray(annotations(tr)[0], float), np.asarray(te.use_case)
        else:
            te_idx, tr_idx = np.flatnonzero(src == job), np.flatnonzero(src != job)
            tr, Htr, te, strata = full.subset(tr_idx), H[tr_idx], full.subset(te_idx), np.full(len(te_idx), job)
        r, fl = route(proto, tr, Htr, te, pool)
        np.savez_compressed(out / f"{job.lstrip('@')}.npz", strata=strata, flagged=fl,
                            **{f"{f}_{k}": r[k][f] for k in ORDER for f in ("q", "t", "arm")})
        print("saved", job, len(te), flush=True)


def load_part(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    return ({k: {f: z[f"{f}_{k}"] for f in ("q", "t", "arm")} for k in ORDER}, z["strata"], z["flagged"])


def merge(out: Path):
    folds = sorted(p for p in out.glob("*.npz") if p.stem not in ("never-used", "fresh"))
    parts, strata, per_ds = [], [], {}
    for p in folds:
        r, st, fl = load_part(p)
        parts.append(r)
        strata.append(st)
        per_ds[p.stem] = {"n": int(len(st)), "flagged": float(np.mean(fl)),
                          **{k: float((r[k]["q"] - r["d"]["q"]).mean()) for k in ORDER if k != "d"}}
    lodo = summarise(parts, np.concatenate(strata), ARMS)
    ok = [k for k in ORDER if eligible(lodo[k])]
    pick = min(ok, key=lambda k: lodo[k]["seconds"])
    confirm = {}
    for name, stem in (("never-used datasets", "never-used"), ("fresh test", "fresh")):
        if (out / f"{stem}.npz").exists():
            r, st, fl = load_part(out / f"{stem}.npz")
            confirm[name] = {"n": int(len(st)), "flagged": float(np.mean(fl)), **summarise([r], st, ARMS)}
    loses = {n: bool(pick != "d" and c[pick]["p"] < ALPHA and c[pick]["diff"] < 0) for n, c in confirm.items()}
    ship = pick if not any(loses.values()) else "c"
    report(lodo, per_ds, ok, pick, confirm, loses, ship)


def report(lodo, per_ds, ok, pick, confirm, loses, ship):
    res = {"round": 2, "lodo": lodo, "per_dataset": per_ds, "eligible": ok, "pick": pick, "confirm": confirm,
           "confirm_loss": loses, "ship": ship}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lodo2.json").write_text(json.dumps(res, indent=2))

    star = lambda r: "" if "p" not in r else "**" if r["p"] < 0.01 else "*" if r["p"] < 0.05 else ""
    def rows(tab):
        L = ["| variant | quality | vs (d) | one-sided 95% bound | mean s | p90 s | 4B / 0.6B |", "|---|---|---|---|---|---|---|"]
        for k in ORDER:
            r = tab[k]
            d = f"{r['diff']:+.4f}{star(r)} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]" if "diff" in r else ""
            lb = f"{r['lower95']:+.4f}" if "lower95" in r else ""
            L.append(f"| {NAMES[k]} | {r['quality']:.4f} | {d} | {lb} | {r['seconds']:.1f} | {r['p90_seconds']:.1f} | "
                     f"{r['mix']['qwen3-4b']:.0%} / {r['mix']['qwen3-0.6b']:.0%} |")
        return L
    L = ["# Balanced, round 2: with the hallucination penalty, leave one dataset out", "",
         "Same rule as round 1 (lodo.md, pre-declared in decision.md); variants (e) and (f) added from the decision-algorithm "
         "research after round 1 started, so this round is labelled separately. Risk models refitted in every fold. "
         f"{len(per_ds)} datasets, {sum(v['n'] for v in per_ds.values()):,} questions; bootstrap by dataset "
         "(* p < 0.05, ** p < 0.01).", ""] + rows(lodo)
    L += ["", f"Eligible: {', '.join(NAMES[k] for k in ok)}. **Pick: {NAMES[pick]}.**", ""]
    for name, c in confirm.items():
        L += [f"## Confirmation: {name} (n = {c['n']:,}; {c['flagged']:.0%} flagged unfamiliar)", ""] + rows(c) + [""]
    L += [f"**Ship: {NAMES[ship]}**" + (" (the pick)" if ship == pick else " (the pick lost on a confirmation set)"), "",
          "## Per held-out dataset (difference against (d))", "",
          "| dataset | n | flagged | " + " | ".join(k for k in ORDER if k != "d") + " |", "|---|---|---|" + "---|" * 5]
    L += [f"| {ds} | {v['n']} | {v['flagged']:.0%} | " + " | ".join(f"{v[k]:+.3f}" for k in ORDER if k != "d") + " |"
          for ds, v in per_ds.items()]
    (OUT / "lodo2.md").write_text(chr(10).join(L) + chr(10), encoding="utf-8")
    print(chr(10).join(L))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="", help="comma-separated held-out datasets and/or @never-used,@fresh")
    ap.add_argument("--parts", default=str(repo_path("runs", "lodo2")))
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.jobs:
        run_jobs([j for j in a.jobs.split(",") if j], Path(a.parts))
    if a.merge:
        merge(Path(a.parts))


if __name__ == "__main__":
    main()
