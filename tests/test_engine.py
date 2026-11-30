"""End to end on synthetic data: build an artifact -> route through the runtime engine -> calibrate a machine."""
import json
from dataclasses import replace

import numpy as np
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
    bal = absolute.modes["balanced"]
    if bal.time_curve == "log_ratio":          # scale-free: the same per-doubling setting on any machine
        ref = relative.modes["balanced"]
        assert bal.per_doubling == ref.per_doubling
        if ref.lam > 0:                         # the seconds part moves to this machine's seconds
            assert abs(bal.lam - ref.lam / cal["speed_factor"]) < 1e-9 and abs(bal.beyond_s - ref.beyond_s * cal["speed_factor"]) < 1e-9
    else:
        assert bal.lam == cal["absolute_modes"]["balanced"]["lam"]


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


def test_economy_takes_the_cheapest_model_close_enough_to_the_best():
    from llm_router.policy import ModeConfig, decide
    from llm_router.routers.base import Prediction

    q = np.array([[0.95, 0.97, 0.99], [0.30, 0.55, 0.80]])      # an easy and a medium question; models small -> big
    lat = np.array([[2.0, 5.0, 12.0], [2.0, 5.0, 12.0]])
    ch = decide(ModeConfig("economy", "economy", margin=0.1), Prediction(q=q, tokens=lat), lat)
    assert list(ch) == [0, 2]                                     # easy: the small model; medium: only the big one is close


def test_difficulty_head_orders_questions_by_how_many_models_solve_them():
    from llm_router.routers.irt import DifficultyHead

    data, _ = make_synthetic(n=1500, seed=9)
    head = DifficultyHead(epochs=300).fit(data, tau=0.5)
    solved = np.nanmean(data.Q >= 0.5, axis=1)
    d = head.difficulty(data)
    assert np.corrcoef(d, solved)[0, 1] < -0.3
    p = head.proba(data)
    assert p.shape == data.Q.shape and np.all((p >= 0) & (p <= 1))


def test_short_prompt_rule_sends_short_prompts_to_the_configured_model(artifact):
    """router.json "rules.short_prompt": at most N words go to the named model in the listed modes, with the reason shown."""
    from llm_router.system import ShortPromptRule
    out, pool, engine = artifact
    cheap = pool.arm_ids[0]
    meta = json.loads((out / "router.json").read_text())
    meta["rules"] = {"short_prompt": {"max_words": 2, "max_tokens": None, "arm": cheap, "applies_to": ["fast", "balanced"]}}
    (out / "router.json").write_text(json.dumps(meta))
    eng = engine()
    short = eng.route("hi there", "balanced")
    assert short.arm == cheap and short.explanation.reason == "short-prompt rule"
    assert any("short prompt" in n for n in short.notes)
    assert eng.route("write a python function to parse a csv file", "balanced").explanation.reason != "short-prompt rule"
    assert eng.route("hi there", "accurate").explanation.reason != "short-prompt rule"
    rule = ShortPromptRule({"max_words": 2, "max_tokens": 6})
    assert rule.matches("ok") and rule.matches("2+2 equals what here", prompt_tokens=5.0)
    assert rule.matches("please explain how transformers use attention", prompt_tokens=12.0) is None
    assert ShortPromptRule.load({"rules": {"short_prompt": {"enabled": False, "max_words": 2}}}) is None


def test_per_doubling_balanced_ignores_machine_speed_and_explains_the_slowdown():
    """q - k log2(t / t_fastest): multiplying every time by 3.5 changes no choice; the reason names the slowdown."""
    from llm_router.policy import ModeConfig, Prediction, decide, explain
    rng = np.random.default_rng(0)
    q, lat = rng.uniform(0.2, 0.8, (500, 5)), rng.uniform(2, 60, (500, 5))
    pred = Prediction(q=q, tokens=np.zeros_like(q))
    cfg = ModeConfig("balanced", "tradeoff", time_curve="log_ratio", per_doubling=0.11)
    a, b = decide(cfg, pred, lat), decide(cfg, pred, 3.5 * lat)
    assert (np.asarray(a) == np.asarray(b)).all()
    # the user's demo case: +0.10 quality, 5 points less risk counted in, 2.66x the wait -> not worth it at 0.11
    row = Prediction(q=np.array([[0.37, 0.51, 0.61 + 0.05]]), tokens=np.zeros((1, 3)))
    t = np.array([[3.8, 11.8, 31.4]])
    c = int(decide(cfg, row, t)[0])
    assert c != 2
    reason = explain(cfg, ["s", "m", "l"], row, t, c).reason
    assert "x the fastest" in reason or "x as long" in reason


def test_router_json_modes_without_the_new_fields_still_load():
    from llm_router.policy import ModeConfig, Prediction, utility
    old = {"name": "balanced", "kind": "tradeoff", "lam": 0.0173, "budget_s": 5.0, "beta": 1.0, "w_depth": 0.5,
           "allowed_arms": None, "notes": "knee of validation curve"}
    cfg = ModeConfig(**old)
    assert cfg.time_curve == "seconds"
    pred = Prediction(q=np.array([[0.5, 0.6]]), tokens=np.zeros((1, 2)))
    assert np.allclose(utility(cfg, pred, np.array([[2.0, 10.0]])), [[0.5 - 0.0346, 0.6 - 0.173]])


def test_fit_modes_takes_a_stated_balanced_rule():
    data, pool = make_synthetic(n=1200, seed=5)
    tr, va, _ = split_indices(len(data), seed=2)
    r = KNNRouter(k=16).fit(data.subset(tr))
    modes, _ = fit_modes(r, data.subset(va), pool, balanced={"time_curve": "log_ratio", "per_doubling": 0.11})
    assert modes["balanced"].time_curve == "log_ratio" and modes["balanced"].per_doubling == 0.11
    assert "lam =" in modes["balanced"].notes
    hyb, _ = fit_modes(r, data.subset(va), pool, balanced={"time_curve": "log_ratio", "per_doubling": 0.08, "lam": 0.02,
                                                            "beyond_s": 15.0})
    b = hyb["balanced"]
    assert (b.per_doubling, b.lam, b.beyond_s) == (0.08, 0.02, 15.0) and "beyond 15s" in b.notes


def test_hybrid_adds_a_seconds_cost_only_beyond_its_threshold():
    from llm_router.policy import ModeConfig, Prediction, slowdown, utility
    cfg = ModeConfig("balanced", "tradeoff", time_curve="log_ratio", per_doubling=0.08, lam=0.02, beyond_s=15.0)
    q, lat = np.array([[0.4, 0.5, 0.6]]), np.array([[3.0, 12.0, 40.0]])
    want = q - 0.08 * np.log2(slowdown(lat)) - 0.02 * np.array([[0.0, 0.0, 25.0]])
    assert np.allclose(utility(cfg, Prediction(q=q, tokens=np.zeros_like(q)), lat), want)


def test_quality_guard_never_picks_a_model_far_below_the_best():
    from llm_router.policy import ModeConfig, Prediction, decide, within_gap
    rng = np.random.default_rng(1)
    q, lat = rng.uniform(0.2, 0.8, (400, 5)), rng.uniform(1, 60, (400, 5))
    pred = Prediction(q=q, tokens=np.zeros_like(q))
    cfg = ModeConfig("balanced", "tradeoff", time_curve="log_ratio", per_doubling=0.08, lam=0.02, beyond_s=15.0, max_gap=0.10)
    c = np.asarray(decide(cfg, pred, lat))
    assert (q[np.arange(400), c] >= q.max(1) - 0.10 - 1e-9).all()
    free = np.asarray(decide(ModeConfig("balanced", "tradeoff", time_curve="log_ratio", per_doubling=0.08, lam=0.02,
                                        beyond_s=15.0), pred, lat))
    assert (free != c).any() and (q[np.arange(400), free] < q.max(1) - 0.10).any()
    mask = np.array([True, True, True, True, False])          # the best is taken over allowed models only (masking is separate)
    assert within_gap(cfg, np.array([[0.5, 0.45, 0.3, 0.2, 0.9]]), mask).tolist() == [[True, True, False, False, True]]


def test_engine_explains_when_the_quality_guard_binds(artifact):
    out, pool, engine = artifact
    eng = engine()
    eng.modes["balanced"] = replace(eng.modes["balanced"], max_gap=0.0)        # only the best predicted model is allowed
    for text in ["write a python function to parse a csv file", "summarise this meeting", "what is 12*7?"]:
        rq = eng.route(text, "balanced")
        q = rq.explanation.q
        assert q[rq.arm] >= max(q[a] for a in q if a in pool.arm_ids) - 1e-9 or rq.explanation.reason.startswith("a message")
        if any("quality guard" in n for n in rq.notes):
            assert "not considered" in next(n for n in rq.notes if "quality guard" in n)
