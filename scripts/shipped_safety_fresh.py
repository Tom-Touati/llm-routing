"""The shipped artifact on the fresh test: hallucination per mode, the fast-mode hallucination penalty, and abstention.

  python scripts/shipped_safety_fresh.py  -> reports/hallucination/shipped.{json,md}

Decisions exactly as the CLI makes them (artifacts/router: router.pkl, halluc.pkl, checkable.pkl, router.json) on the
1,584 fresh-test questions (near-duplicates of training removed). Hallucination = the automatic label of
scripts/hallucination.py, measured on the questions where it is defined.

Abstention (offline): the router declines to answer when the chosen model's predicted quality is below a threshold
("I'm not confident; please check a source"). Thresholds are set to decline 5%, 10%, 20% or 30% of questions.
Reported: accuracy on the questions it still answers, hallucination rate on those, and the same for declining the
same share at random (what abstention would buy with no signal at all).
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from hallucination import h_matrix  # noqa: E402
from llm_router.arms import load_pool  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency  # noqa: E402
from llm_router.routers.base import QualityRouter  # noqa: E402

ART = ROOT / "artifacts" / "router"
OUT = ROOT / "reports" / "hallucination"


def ci(d, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def main():
    meta = json.loads((ART / "router.json").read_text())
    arms = meta["arm_ids"]
    pool = load_pool(arm_ids=arms)
    e = meta.get("embedder") or pool.embedder
    emb = (e["name"], e["backend"]) if isinstance(e, dict) else tuple(e)
    d1, _ = build_router_data(pool, arms, quality_source="auto_only", embedder=emb)
    d2, _ = build_router_data(pool, arms, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=emb)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    s2 = np.array([split[i] for i in d2.ids])
    te, tr2 = np.flatnonzero(s2 == "fresh_test"), np.flatnonzero(s2 == "train")
    ref = np.vstack([d1.emb, d2.emb[tr2]])
    X = d2.emb[te]
    dup = np.zeros(len(X), dtype=bool)
    for s in range(0, len(X), 1024):
        dup[s:s + 1024] = (X[s:s + 1024] @ ref.T).max(1) >= 0.95
    x = d2.subset(te[~dup])
    n, i = len(x), np.arange(len(x))
    recs = {r["id"]: r for r in read_jsonl(ROOT / "data" / "benchmark_more.jsonl")}
    labels = {}
    for f in sorted((ROOT / "runs" / "labels_more").glob("*.jsonl")):
        for r in read_jsonl(f):
            labels[(r["prompt_id"], r["arm"])] = r
    H = h_matrix(x, recs, labels)
    chk = np.isfinite(H).any(1)
    Q = np.where(np.isfinite(x.Q), x.Q, 0.0)
    L = x.L
    router = QualityRouter.load(ART / "router.pkl")
    pred = router.predict(x)
    lat = predicted_latency(pool, arms, x.prompt_tokens, pred.tokens)
    risk = np.clip(QualityRouter.load(ART / "halluc.pkl").predict(x).q, 0, 1) * \
        np.clip(QualityRouter.load(ART / "checkable.pkl").predict(x).q, 0, 1)
    deep_capable = [pool.arm(a).deep_capable for a in arms]
    res = {"n": n, "checkable": float(chk.mean()), "modes": {}, "abstention": {}}

    def outcome(c):
        h = H[i, c]
        hv = np.isfinite(h) & chk
        return {"quality": float(Q[i, c].mean()), "latency_s": float(L[i, c].mean()),
                "halluc_rate": float(np.nanmean(h[hv])), "n_checkable_answers": int(hv.sum())}

    choices = {}
    for mode in ("fast", "balanced", "accurate"):
        cfg = ModeConfig(**meta["modes"][mode])
        mask = arm_mask(cfg, arms, deep_capable)
        c0 = np.asarray(decide(cfg, pred, lat, mask), int)
        choices[mode] = c0
        res["modes"][mode] = outcome(c0)
        mu = float(os.environ.get(f"MU_{mode.upper()}", meta.get("halluc_penalty", {}).get(mode, 0.0) or 1.0))
        c1 = np.asarray(decide(cfg, replace(pred, q=pred.q - mu * risk), lat, mask), int)
        o = outcome(c1)
        both = chk & np.isfinite(H[i, c0]) & np.isfinite(H[i, c1])
        o["d_halluc"] = float((H[i, c1] - H[i, c0])[both].mean())
        o["d_halluc_ci"] = ci((H[i, c1] - H[i, c0])[both])
        o["d_quality"] = float((Q[i, c1] - Q[i, c0]).mean())
        o["d_quality_ci"] = ci(Q[i, c1] - Q[i, c0])
        o["d_latency_s"] = float((L[i, c1] - L[i, c0]).mean())
        o["mu"] = mu
        res["modes"][f"{mode} + hallucination penalty"] = o
        if mode in ("fast", "balanced"):
            choices[f"{mode} + penalty"] = c1

    rng = np.random.default_rng(0)
    for (mode, c), by in [((m, c), b) for m, c in choices.items() for b in ("low predicted quality", "high hallucination risk")]:
        conf = pred.q[i, c] if by == "low predicted quality" else -risk[i, c]
        mode = f"{mode}, decline by {by}"
        rows = {}
        for share in (0.05, 0.10, 0.20, 0.30):
            t = np.quantile(conf, share)
            ans = conf > t
            h = H[i, c]
            hv = np.isfinite(h) & chk
            rand = []
            for _ in range(200):
                keep = rng.random(n) >= share
                rand.append((Q[i, c][keep].mean(), np.nanmean(h[keep & hv])))
            rows[f"decline {int(share * 100)}%"] = {
                "declined": float(1 - ans.mean()), "accuracy_answered": float(Q[i, c][ans].mean()),
                "halluc_answered": float(np.nanmean(h[ans & hv])),
                "accuracy_declined": float(Q[i, c][~ans].mean()),
                "random_accuracy_answered": float(np.mean([r[0] for r in rand])),
                "random_halluc_answered": float(np.mean([r[1] for r in rand])),
                "hallucinations_avoided_share": float(np.nansum(h[~ans & hv]) / max(1, np.nansum(h[hv])))}
        res["abstention"][mode] = {"answer_all": {"accuracy": float(Q[i, c].mean()),
                                                  "halluc": float(np.nanmean(H[i, c][np.isfinite(H[i, c]) & chk]))},
                                   **rows}
    # the CLI's warning: chosen model's risk >= meta["halluc_warn"] (threshold set on training questions)
    warn_t = meta.get("halluc_warn")
    if warn_t is not None:
        res["warning"] = {}
        for mode, c in (("fast", choices["fast"]), ("balanced (as shipped, with penalty)", choices["balanced + penalty"]),
                        ("accurate", choices["accurate"])):
            w = risk[i, c] >= warn_t
            h = H[i, c]
            hv = np.isfinite(h) & chk
            res["warning"][mode] = {"warned": float(w.mean()), "halluc_warned": float(np.nanmean(h[w & hv])),
                                    "halluc_not_warned": float(np.nanmean(h[~w & hv])),
                                    "accuracy_warned": float(Q[i, c][w].mean()), "accuracy_not_warned": float(Q[i, c][~w].mean()),
                                    "share_of_hallucinations_warned": float(np.nansum(h[w & hv]) / max(1, np.nansum(h[hv])))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shipped.json").write_text(json.dumps(res, indent=1))
    md = ["# The shipped router: hallucination, the fast-mode penalty, and abstention (fresh test)", "",
          f"{n} fresh-test questions; {res['checkable']:.0%} are checkable for hallucination (scripts/hallucination.py). "
          "Decisions as the CLI makes them.", "",
          "| mode | quality | seconds | hallucination rate (checkable answers) | change from the penalty (95% CI) |",
          "|---|---|---|---|---|"]
    for mode, o in res["modes"].items():
        chg = (f"hallucination {o['d_halluc']:+.1%} [{o['d_halluc_ci'][0]:+.1%}, {o['d_halluc_ci'][1]:+.1%}], "
               f"quality {o['d_quality']:+.3f} [{o['d_quality_ci'][0]:+.3f}, {o['d_quality_ci'][1]:+.3f}], "
               f"{o['d_latency_s']:+.1f} s") if "d_halluc" in o else ""
        md.append(f"| {mode} | {o['quality']:.3f} | {o['latency_s']:.1f} | {o['halluc_rate']:.1%} | {chg} |")
    md += ["", "## Abstention: decline the questions the router is least sure of", "",
           "Accuracy and hallucination rate on the questions still answered; in brackets, declining the same share at random.", "",
           "| mode | declined | accuracy on answered | hallucination on answered | share of all hallucinations avoided |",
           "|---|---|---|---|---|"]
    for mode, rows in res["abstention"].items():
        a0 = rows["answer_all"]
        md.append(f"| {mode} | 0% | {a0['accuracy']:.3f} | {a0['halluc']:.1%} | 0% |")
        for k, r in rows.items():
            if k == "answer_all":
                continue
            md.append(f"| {mode} | {r['declined']:.0%} | {r['accuracy_answered']:.3f} ({r['random_accuracy_answered']:.3f}) | "
                      f"{r['halluc_answered']:.1%} ({r['random_halluc_answered']:.1%}) | {r['hallucinations_avoided_share']:.0%} |")
    if "warning" in res:
        md += ["", f"## The CLI's warning (chosen model's hallucination risk >= {warn_t:.2f}, the top 10% on training questions)", "",
               "| mode | answers warned | hallucination: warned / not warned | accuracy: warned / not warned | share of all hallucinations warned |",
               "|---|---|---|---|---|"]
        for mode, w in res["warning"].items():
            md.append(f"| {mode} | {w['warned']:.0%} | {w['halluc_warned']:.0%} / {w['halluc_not_warned']:.0%} | "
                      f"{w['accuracy_warned']:.2f} / {w['accuracy_not_warned']:.2f} | {w['share_of_hallucinations_warned']:.0%} |")
    (OUT / "shipped.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
