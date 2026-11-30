"""Very-simple-request gate (scripts/simple_round.py, reports/simple_requests/results.md): the policy's use-case
assignment and thresholds on synthetic data, then the probes through the shipped engine (skipped without the artifact)."""
import json

import numpy as np
import pytest

from llm_router.io_utils import repo_path
from llm_router.routers.simple import SimpleRequestDetector, SimpleRequestPolicy
from llm_router.system import SimpleRequestGate

SIMPLE = ["create a list in python with the numbers 1 to 5", "how do I reverse a string in python?", "what is 12*7?",
          "What is the capital of Canada?"]
NOT_SIMPLE = ["write a function that finds the longest palindromic substring in O(n) time",
              "write a function that finds the longest palindromic substring in O(n) time (Manacher's algorithm)"]
REASON = "a very simple request"


def policy_cfg():
    return {"by_use_case": {"developer": "qwen2.5-coder-1.5b", "analyst": "qwen3-0.6b"}, "default_arm": "qwen3-1.7b",
            "applies_to": ["fast", "balanced"], "close": 0.05, "n_simple": 10, "reference_arm": "qwen3-4b",
            "evidence_by_use_case": {"analyst": {"n_dev": 5, "quality": {"qwen3-0.6b": 0.98, "qwen3-4b": 0.94},
                                                 "seconds": {"qwen3-0.6b": 1.7, "qwen3-4b": 12.6}}},
            "use_case_centroids": {"developer": [1.0, 0.0, 0.0], "analyst": [0.0, 1.0, 0.0]}}


def test_policy_nearest_centroid_and_default():
    pol = SimpleRequestPolicy(policy_cfg())
    emb = np.array([[0.9, 0.1, 0.0], [0.1, 2.0, 0.3], [0.0, 0.0, 0.0]])
    assert pol.use_case(emb)[:2] == ["developer", "analyst"]
    assert pol.arm(emb)[:2] == ["qwen2.5-coder-1.5b", "qwen3-0.6b"]
    assert SimpleRequestPolicy({"default_arm": "qwen3-1.7b"}).arm(emb) == ["qwen3-1.7b"] * 3   # no centroids: default


def test_gate_flags_only_listed_modes_and_threshold():
    rng = np.random.default_rng(0)
    E, y = rng.normal(size=(200, 3)), np.r_[np.ones(100), np.zeros(100)]
    E[:100, 0] += 3
    det = SimpleRequestDetector(C=1.0, use_hand=False).fit(E, y, ["x"] * 200)
    det.threshold = 0.9
    cfg = policy_cfg()
    gate = SimpleRequestGate(det, SimpleRequestPolicy(cfg), cfg)
    assert gate.flags(0.95, "balanced") and gate.flags(0.95, "fast")
    assert not gate.flags(0.95, "accurate") and not gate.flags(0.95, "deep") and not gate.flags(0.5, "balanced")
    note = gate.note(0.97, "analyst", "qwen3-0.6b")
    assert "P = 97%" in note and "judged on 10 very simple requests" in note and "0.98" in note and "10.9 s sooner" in note


ART = repo_path("artifacts", "router")


@pytest.fixture(scope="module")
def engine():
    if not ((ART / "simple.pkl").exists() and (ART / "simple.json").exists() and (ART / "router.pkl").exists()):
        pytest.skip("no shipped very-simple-request artifact")
    if not json.loads((ART / "simple.json").read_text()).get("wired", True):
        pytest.skip("the very-simple-request detector did not pass its gate")
    from llm_router.serve.engine import RouterEngine

    try:
        return RouterEngine(timing="relative")
    except Exception as e:                       # no embedder or models on this machine
        pytest.skip(f"engine not available: {e}")


def simple_note(r):
    return [n for n in r.notes if n.startswith("very simple request")]


@pytest.mark.parametrize("text", SIMPLE)
@pytest.mark.parametrize("mode", ["fast", "balanced"])
def test_simple_probes_go_to_the_policy_model(engine, text, mode):
    r = engine.route(text, mode)
    gate = engine.system.simple
    assert gate is not None
    x = engine.features(text)
    assert float(gate.probability(x)[0]) >= gate.detector.threshold
    if r.explanation.reason.startswith(REASON):          # overridden: the policy's model, with the evidence note
        assert r.arm == gate.choose(x)[1] and simple_note(r)
    else:                                                # kept: the policy's model would not have been faster
        assert gate.choose(x)[1] != r.arm and not simple_note(r)


@pytest.mark.parametrize("text", NOT_SIMPLE)
@pytest.mark.parametrize("mode", ["fast", "balanced"])
def test_manacher_is_not_flagged(engine, text, mode):
    r = engine.route(text, mode)
    gate = engine.system.simple
    assert float(gate.probability(engine.features(text))[0]) < gate.detector.threshold
    assert not simple_note(r) and not r.explanation.reason.startswith(REASON)


@pytest.mark.parametrize("mode", ["accurate", "deep"])
def test_accurate_and_deep_are_left_alone(engine, mode):
    if mode not in engine.modes:
        pytest.skip(f"no {mode} mode")
    r = engine.route(SIMPLE[0], mode)
    assert not simple_note(r) and not r.explanation.reason.startswith(REASON)
