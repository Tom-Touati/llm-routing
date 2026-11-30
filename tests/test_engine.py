"""End to end on synthetic data: build an artifact -> route through the runtime engine -> calibrate a machine."""
import json
from dataclasses import replace

import pytest

from llm_router.arms import Pool
from llm_router.build import ArtifactBuilder
from llm_router.eval.experiment import RouterSpec
from llm_router.modes_fit import evaluate_modes, fit_modes
from llm_router.routers import KNNRouter
from llm_router.serve import engine as E
from llm_router.serve import timing as T
from llm_router.synthetic import make_synthetic, split_indices

MODES = ("fast", "balanced", "accurate", "deep")


def test_modes_behave_as_promised():
    data, pool = make_synthetic(n=2000, seed=5)
    tr, va, te = split_indices(len(data), seed=2)
    r = KNNRouter(k=32).fit(data.subset(tr))
    modes, info = fit_modes(r, data.subset(va), pool)
    res = evaluate_modes(r, data.subset(te), pool, modes)
    assert res["fast"]["latency_mean_s"] <= res["balanced"]["latency_mean_s"] + 1e-9
    assert res["accurate"]["quality"] >= res["balanced"]["quality"] - 0.02
    assert res["fast"]["share_within_budget"] >= 0.8


def slower(pool: Pool, factor: float) -> Pool:
    return replace(pool, profiles={m: replace(p, prefill_tps=p.prefill_tps / factor, decode_tps=p.decode_tps / factor,
                                              overhead_s=p.overhead_s * factor) for m, p in pool.profiles.items()})


@pytest.fixture
def artifact(tmp_path, monkeypatch):
    data, pool = make_synthetic(n=1500, seed=6)
    spec = RouterSpec("knn", False, [lambda: KNNRouter(k=16)])
    ArtifactBuilder(data, pool, spec=spec).build(tmp_path)
    slow = slower(pool, 2.0)
    fake = lambda arm_ids=None, profile_path=None, config_path=None: slow if profile_path else pool
    monkeypatch.setattr(E, "load_pool", fake)
    monkeypatch.setattr(T, "load_pool", fake)

    def engine(**kw):
        eng = E.RouterEngine(tmp_path, **kw)
        eng.embedder = type("H", (), {"encode": staticmethod(lambda texts: data.emb[: len(texts)])})()
        return eng
    return tmp_path, pool, engine


def test_build_and_route(artifact):
    out, pool, engine = artifact
    meta = json.loads((out / "router.json").read_text())
    assert set(meta["modes"]) == set(MODES) and (out / "calib.npz").exists() and "remote" in meta
    eng = engine()
    for mode in MODES:
        rq = eng.route("write a python function to parse a csv file", mode, with_basic=True)
        assert rq.arm in pool.arm_ids and rq.basic_arm in pool.arm_ids
        assert rq.explanation.reason and rq.ranking[0] == rq.arm


def test_relative_timing_keeps_choices_on_a_slower_machine(artifact, tmp_path):
    """A machine twice as slow for every model: relative timing shows doubled seconds and makes the same choices."""
    out, _, engine = artifact
    reference = engine()
    cal = T.MachineCalibration(out, local_profile=tmp_path / "local.json").fit()
    assert abs(cal["speed_factor"] - 2.0) < 1e-6
    relative = engine(timing="relative")
    assert relative.timing.calibrated and abs(relative.timing.scale - 2.0) < 1e-6
    for mode in ("fast", "balanced"):
        a, b = relative.route("summarise this meeting", mode), reference.route("summarise this meeting", mode)
        assert a.arm == b.arm
        assert abs(a.explanation.latency_s[a.arm] - 2 * b.explanation.latency_s[b.arm]) < 1e-6
    absolute = engine(timing="absolute")
    assert absolute.modes["balanced"].lam == cal["absolute_modes"]["balanced"]["lam"]


def test_fixed_cost_per_call_is_shown_not_scaled(artifact, tmp_path, monkeypatch):
    """A machine as fast as the reference but with 1 s more fixed cost per call: choices unchanged, shown +1 s."""
    out, pool, engine = artifact
    costly = replace(pool, profiles={m: replace(p, overhead_s=p.overhead_s + 1.0) for m, p in pool.profiles.items()})
    fake = lambda arm_ids=None, profile_path=None, config_path=None: costly if profile_path else pool
    monkeypatch.setattr(E, "load_pool", fake)
    monkeypatch.setattr(T, "load_pool", fake)
    reference = engine()
    cal = T.MachineCalibration(out, local_profile=tmp_path / "local.json").fit()
    assert abs(cal["speed_factor"] - 1.0) < 1e-6
    shown = engine(timing="relative")
    for mode in ("fast", "balanced"):
        a, b = shown.route("summarise this meeting", mode), reference.route("summarise this meeting", mode)
        assert a.arm == b.arm
        assert abs(a.explanation.latency_s[a.arm] - (b.explanation.latency_s[b.arm] + 1.0)) < 1e-6
