"""Thresholds chosen from a business requirement stated as an accepted error rate.

  python scripts/thresholds_by_requirement.py   -> reports/thresholds/results.{json,md}

Method (the same for every threshold): the business states the share of errors it accepts; the threshold is chosen
on VALIDATION data (inner split of the training data) as the least restrictive setting whose validation error rate is
at or below the requirement, with a safety margin (the upper end of a 90% bootstrap interval must meet it); then the
chosen threshold is checked on the HELD-OUT fresh test (1,584 questions), reporting whether the requirement held.

Two thresholds, balanced mode, shipped router family (cluster) refit on the training set:
  A. Small-model margin.  Error = a "downgrade error": the router chose a model under 2B, its answer was wrong, and
     a bigger allowed model would have been right. Requirement: downgrade errors <= R% of all questions.
     Threshold: margin subtracted from the small models' predicted quality (larger = fewer small picks, slower).
  B. Hallucination warning. Error = a hallucination among the answers shown WITHOUT a warning (checkable questions,
     label of scripts/hallucination.py). Requirement: <= R% of unwarned answers hallucinated.
     Threshold: warn (or decline) when the chosen model's predicted hallucination risk >= t (lower t = more warnings).
The fast mode's latency promise was set the same way (router.json: "product budget 11.81 s, target 90% within
budget", budget fitted on validation with a safety factor).
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from hallucination import h_matrix  # noqa: E402
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.experiment import concat_data  # noqa: E402
from llm_router.eval.ratios import default_tau  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency  # noqa: E402
from llm_router.routers.base import QualityRouter  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402

ART = ROOT / "artifacts" / "router"
OUT = ROOT / "reports" / "thresholds"
MARGINS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]
REQ_A = [0.15, 0.12, 0.10, 0.08]
REQ_B = [0.15, 0.12, 0.10, 0.08]


def boot_upper(x, q=0.95, B=1000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    return float(np.quantile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)], q))


def main():
    meta = json.loads((ART / "router.json").read_text())
    arms = meta["arm_ids"]
    pool = load_pool(arm_ids=arms)
    params = np.array([pool.models[pool.arm(a).model].params_b for a in arms])
    small_vec = (params < 2.0).astype(float)
    e = meta.get("embedder") or pool.embedder
    emb = (e["name"], e["backend"]) if isinstance(e, dict) else tuple(e)
    d1, _ = build_router_data(pool, arms, quality_source="auto_only", embedder=emb)
    d2, _ = build_router_data(pool, arms, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=emb)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    s2 = np.array([split[i] for i in d2.ids])
    train = concat_data(d1, d2.subset(np.flatnonzero(s2 == "train")))
    te = np.flatnonzero(s2 == "fresh_test")
    X = d2.emb[te]
    dup = np.zeros(len(X), dtype=bool)
    for s in range(0, len(X), 1024):
        dup[s:s + 1024] = (X[s:s + 1024] @ train.emb.T).max(1) >= 0.95
    test = d2.subset(te[~dup])
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    tr, va = train.subset(np.flatnonzero(inner == "train")), train.subset(np.flatnonzero(inner == "val"))
    recs, labels, graders = {}, {}, {}
    for p in ("benchmark.jsonl", "benchmark_more.jsonl"):
        for r in read_jsonl(ROOT / "data" / p):
            recs[r["id"]] = r
            graders[r["id"]] = r["grader"]
    for d in ("labels", "labels_more"):
        for f in sorted((ROOT / "runs" / d).glob("*.jsonl")):
            for r in read_jsonl(f):
                if r["arm"] in arms:
                    labels[(r["prompt_id"], r["arm"])] = r
    proto = QualityRouter.load(ART / "router.pkl")
    cfg = ModeConfig(**meta["modes"]["balanced"])
    mask = np.asarray(arm_mask(cfg, arms, [pool.arm(a).deep_capable for a in arms]), bool)

    def setup(fit_data, data):
        """Fit quality + hallucination predictors on fit_data; outcomes and predictions on data."""
        qr = proto.clone().fit(fit_data)
        Hf = h_matrix(fit_data, recs, labels)
        hr = proto.clone().fit(replace(fit_data, Q=Hf))
        ar = proto.clone().fit(replace(fit_data, Q=np.repeat(np.isfinite(Hf).any(1, keepdims=True).astype(float), len(arms), 1)))
        pred = qr.predict(data)
        lat = predicted_latency(pool, arms, data.prompt_tokens, pred.tokens)
        risk = np.clip(hr.predict(data).q, 0, 1) * np.clip(ar.predict(data).q, 0, 1)
        tau = default_tau([graders[i] for i in data.ids])
        Q = np.where(np.isfinite(data.Q), data.Q, 0.0)
        H = h_matrix(data, recs, labels)
        return pred, lat, risk, Q, Q >= tau[:, None], H, data.L

    def downgrade_errors(pred, lat, ok, margin):
        c = np.asarray(decide(cfg, replace(pred, q=pred.q - margin * small_vec[None, :]), lat, mask), int)
        n = len(c)
        bigger_ok = np.array([bool((ok[j] & (params > params[c[j]]) & mask).any()) for j in range(n)])
        return c, ((params[c] < 2.0) & ~ok[np.arange(n), c] & bigger_ok).astype(float)

    res = {"A_small_model_margin": {}, "B_hallucination_warning": {}}
    V = setup(tr, va)
    T = setup(train, test)
    iv, it = np.arange(len(va)), np.arange(len(test))
    # A. small-model margin
    val_rates = {m: downgrade_errors(V[0], V[1], V[4], m)[1] for m in MARGINS}
    for R in REQ_A:
        ok_m = [m for m in MARGINS if boot_upper(val_rates[m], 0.95) <= R]
        m = min(ok_m) if ok_m else max(MARGINS)
        c, err = downgrade_errors(T[0], T[1], T[4], m)
        res["A_small_model_margin"][f"<= {R:.0%}"] = {
            "margin": m, "val_rate": float(val_rates[m].mean()), "test_rate": float(err.mean()),
            "met_on_test": bool(err.mean() <= R), "test_quality": float(T[3][it, c].mean()), "test_latency_s": float(T[6][it, c].mean()),
            "no_margin_test": {"rate": float(downgrade_errors(T[0], T[1], T[4], 0.0)[1].mean())}}
    # B. hallucination warning threshold (balanced mode as shipped: with the hallucination penalty)
    def chosen_risk(P):
        c = np.asarray(decide(cfg, replace(P[0], q=P[0].q - 1.0 * P[2]), P[1], mask), int)
        i = np.arange(len(c))
        h = P[5][i, c]
        return c, P[2][i, c], h
    cv, rv, hv = chosen_risk(V)
    ct, rt, ht = chosen_risk(T)
    grid = np.unique(np.quantile(rv, np.linspace(0.5, 1.0, 51)))
    for R in REQ_B:
        best = None
        for t in sorted(grid, reverse=True):          # from the fewest warnings to the most
            sel = (rv < t) & np.isfinite(hv)
            if sel.sum() >= 30 and boot_upper(hv[sel], 0.95) <= R:
                best = float(t)
                break
        if best is None:
            best = float(grid.min())
        warn_v, warn_t = rv >= best, rt >= best
        sel_t = ~warn_t & np.isfinite(ht)
        res["B_hallucination_warning"][f"<= {R:.0%}"] = {
            "threshold": best, "val_warned": float(warn_v.mean()),
            "val_rate_unwarned": float(np.nanmean(hv[~warn_v])), "test_warned": float(warn_t.mean()),
            "test_rate_unwarned": float(ht[sel_t].mean()), "met_on_test": bool(ht[sel_t].mean() <= R),
            "test_rate_no_warning": float(np.nanmean(ht)),
            "test_accuracy_unwarned": float(T[3][it, ct][~warn_t].mean())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    md = ["# Thresholds chosen from an accepted error rate (balanced mode)", "",
          "Each threshold: chosen on validation data as the least restrictive setting whose error rate meets the "
          "requirement with a safety margin (upper end of a 90% bootstrap interval), then checked on the 1,584 held-out "
          "fresh-test questions. See the docstring of scripts/thresholds_by_requirement.py.", "",
          "## A. Small-model margin: errors caused by choosing too small a model", "",
          "| accepted downgrade errors | margin chosen | validation rate | held-out rate | met? | held-out quality · seconds |",
          "|---|---|---|---|---|---|"]
    for k, v in res["A_small_model_margin"].items():
        md.append(f"| {k} of questions | {v['margin']:.2f} | {v['val_rate']:.1%} | {v['test_rate']:.1%} | "
                  f"{'yes' if v['met_on_test'] else 'no'} | {v['test_quality']:.3f} · {v['test_latency_s']:.1f} |")
    md += [f"", f"No margin: {res['A_small_model_margin']['<= 10%']['no_margin_test']['rate']:.1%} downgrade errors on the held-out test.", "",
           "## B. Hallucination warning: hallucinations among answers shown without a warning", "",
           "| accepted hallucination rate | risk threshold | warned (validation / held-out) | unwarned hallucination (validation / held-out) | met? | held-out accuracy of unwarned answers |",
           "|---|---|---|---|---|---|"]
    for k, v in res["B_hallucination_warning"].items():
        md.append(f"| {k} | {v['threshold']:.3f} | {v['val_warned']:.0%} / {v['test_warned']:.0%} | "
                  f"{v['val_rate_unwarned']:.1%} / {v['test_rate_unwarned']:.1%} | {'yes' if v['met_on_test'] else 'no'} | "
                  f"{v['test_accuracy_unwarned']:.3f} |")
    md += ["", f"Without any warning: {res['B_hallucination_warning']['<= 10%']['test_rate_no_warning']:.1%} of answers hallucinated (checkable questions, held-out)."]
    (OUT / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
