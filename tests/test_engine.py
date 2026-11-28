"""End-to-end on synthetic data: train -> fit modes -> package -> route via the runtime engine."""
import json

import numpy as np

from llm_router.modes_fit import evaluate_modes, fit_modes
from llm_router.package import package
from llm_router.routers import FeatureLogisticRouter, KNNRouter
from llm_router.serve import engine as E
from llm_router.synthetic import make_synthetic, split_indices


def test_modes_behave_as_promised():
    data, pool = make_synthetic(n=2000, seed=5)
    tr, va, te = split_indices(len(data), seed=2)
    r = KNNRouter(k=32).fit(data.subset(tr))
    modes, info = fit_modes(r, data.subset(va), pool)
    res = evaluate_modes(r, data.subset(te), pool, modes)
    assert res["fast"]["latency_mean_s"] <= res["balanced"]["latency_mean_s"] + 1e-9
    assert res["accurate"]["quality"] >= res["balanced"]["quality"] - 0.02
    assert res["fast"]["share_within_budget"] >= 0.8


def test_package_and_route(tmp_path, monkeypatch):
    data, pool = make_synthetic(n=1200, seed=6)
    tr, va, _ = split_indices(len(data), seed=3)
    r = KNNRouter(k=16).fit(data.subset(tr))
    out = package(r, FeatureLogisticRouter("length"), data.subset(np.r_[tr, va]), data.subset(va), pool,
                  out_dir=tmp_path, provenance={"note": "synthetic"})
    meta = json.loads((out / "router.json").read_text())
    assert set(meta["modes"]) == {"fast", "balanced", "accurate", "deep"}
    monkeypatch.setattr(E, "load_pool", lambda arm_ids=None: pool)
    eng = E.RouterEngine(out)
    eng.embedder = type("H", (), {"encode": staticmethod(lambda texts: data.emb[: len(texts)])})()
    for mode in ("fast", "balanced", "accurate", "deep"):
        rq = eng.route("write a python function to parse a csv file", mode, with_basic=True)
        assert rq.arm in pool.arm_ids and rq.basic_arm in pool.arm_ids
        assert rq.explanation.reason
