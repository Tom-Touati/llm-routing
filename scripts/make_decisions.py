"""Per-question routing decisions (the eval_framework input) from saved predictions, plus the shuffled-label control.

  python scripts/make_decisions.py cv --tag cv5_all --families cluster fine_resid_knn topic_trained
      development CV (includes the original test items): out-of-fold predictions -> decisions per family, under the
      shipped demo modes (artifacts/router/router.json), density = mean top-10 similarity to the training folds
  python scripts/make_decisions.py shuffled --family fine_resid_knn
      sanity control: the same CV with every label row shuffled within its use case (topic means kept, per-question
      signal destroyed), scored on the true labels; the learned family's gain over topic_trained should be ~0

Writes reports/eval_framework/decisions/<tag>__<family>.jsonl and reports/eval_framework/shuffled_control.json
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_router.io_utils import write_jsonl  # noqa: E402
from llm_router.policy import ModeConfig, arm_mask, decide  # noqa: E402
from llm_router.routers.base import Prediction  # noqa: E402

OUT = ROOT / "reports" / "eval_framework"


def shipped_modes(arm_ids, pool):
    meta = json.loads((ROOT / "artifacts" / "router" / "router.json").read_text())
    modes = {k: ModeConfig(**v) for k, v in meta["modes"].items() if v["kind"] != "depth"}  # deep needs thinking arms
    deep = [pool.arm(a).deep_capable for a in arm_ids]
    return {k: (m, arm_mask(m, arm_ids, deep)) for k, m in modes.items()}


def density_by_fold(emb, folds):
    dens = np.zeros(len(emb))
    for f in np.unique(folds):
        te, tr = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
        S = emb[te] @ emb[tr].T
        dens[te] = np.sort(S, axis=1)[:, -10:].mean(1)
    return dens


def rows_for(data, q, tok, lat, modes, dens, extra=None):
    pred = Prediction(q=q, tokens=tok)
    ch = {k: decide(m, pred, lat, mask) for k, (m, mask) in modes.items()}
    arms = data.arm_ids
    rows = []
    for i in range(len(data)):
        rows.append({"prompt_id": str(data.ids[i]), "use_case": str(data.use_case[i]), "source": str(data.source[i]),
                     "density": float(dens[i]), "chosen": {k: arms[v[i]] for k, v in ch.items()},
                     "pred_q": {a: round(float(q[i, k]), 4) for k, a in enumerate(arms)},
                     "pred_latency_s": {a: round(float(lat[i, k]), 2) for k, a in enumerate(arms)},
                     "true_q": {a: (None if not np.isfinite(data.Q[i, k]) else float(data.Q[i, k])) for k, a in enumerate(arms)},
                     "latency_s": {a: round(float(data.L[i, k]), 3) for k, a in enumerate(arms)}, **(extra or {})})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cv", "shuffled"])
    ap.add_argument("--tag", default="cv5_all")
    ap.add_argument("--families", nargs="*", default=["cluster", "fine_resid_knn", "topic_trained"])
    ap.add_argument("--family", default="fine_resid_knn")
    ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args()
    import cv_lab

    pool, data = cv_lab.load("auto_only")
    z = np.load(ROOT / "reports" / "cv" / a.tag / "oof.npz", allow_pickle=True)
    assert (z["ids"] == data.ids).all()
    folds = z["folds"]
    modes = shipped_modes(data.arm_ids, pool)
    dens = density_by_fold(data.emb_q, folds)
    (OUT / "decisions").mkdir(parents=True, exist_ok=True)
    if a.what == "cv":
        for f in a.families:
            rows = rows_for(data, z[f"{f}__q"], z[f"{f}__tok"], z[f"{f}__lat"], modes, dens)
            p = OUT / "decisions" / f"{a.tag}__{f}.jsonl"
            write_jsonl(p, rows)
            # fold training ids are not one file; the overlap check is by construction (grouped folds)
            print(f"{p}: {len(rows)} rows")
        return
    # shuffled-label control
    from llm_router.eval.experiment import default_specs
    from llm_router.routers.residual import residual_specs

    rng = np.random.default_rng(7)
    perm = np.arange(len(data))
    for u in np.unique(data.use_case):
        idx = np.flatnonzero(data.use_case == u)
        perm[idx] = rng.permutation(idx)
    shuf = replace(data, Q=data.Q[perm], T=data.T[perm] if data.T is not None else None,
                   L=data.L[perm], conf=None if data.conf is None else data.conf[perm])
    specs = {s.family: s for s in default_specs(None, fast=True) + residual_specs()}
    fams = ["no_routing", "topic_trained", a.family]
    oof, _ = cv_lab.run_cv(pool, shuf, [specs[f] for f in fams], folds, int(folds.max()) + 1, log=lambda m: print(m, flush=True))
    res, _, _, _ = cv_lab.score(data, oof, rival="topic_trained", B=a.B)  # scored on the TRUE labels
    real = json.loads((ROOT / "reports" / "cv" / a.tag / "results.json").read_text())["summary"]
    out = {"family": a.family, "shuffle": "label rows permuted within use case (seed 7); scored on true labels",
           "shuffled": {f: {k: res[f][k] for k in ("auc", "gain_vs_rival", "ci")} for f in fams},
           "real": {f: real.get(f) for f in fams}}
    (OUT / "shuffled_control.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    write_jsonl(OUT / "decisions" / f"shuffled__{a.family}.jsonl",
                rows_for(data, oof[a.family]["q"], oof[a.family]["tok"], oof[a.family]["lat"], modes, dens))


if __name__ == "__main__":
    main()
