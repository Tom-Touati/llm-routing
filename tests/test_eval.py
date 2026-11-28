import numpy as np

from llm_router.eval import curves as C
from llm_router.eval.experiment import default_specs, run_comparison
from llm_router.eval.stats import holm, paired_permutation_pvalue
from llm_router.synthetic import make_synthetic, split_indices


def test_envelope_is_concave_and_monotone():
    lat = np.array([1.0, 2.0, 3.0, 2.5, 4.0])
    q = np.array([0.3, 0.6, 0.65, 0.4, 0.66])
    x, y, _ = C.envelope(lat, q)
    assert list(x) == [1.0, 2.0, 3.0, 4.0] or list(x) == [1.0, 2.0, 4.0]
    assert np.all(np.diff(y) > 0)
    slopes = np.diff(y) / np.diff(x)
    assert np.all(np.diff(slopes) <= 1e-12)


def test_area_hand_computed():
    x, y = np.array([1.0, 3.0]), np.array([0.2, 0.6])
    assert abs(C.area(x, y, 1.0, 3.0, n=10001) - 0.4) < 1e-3


def test_mixture_matches_target_latency():
    Qsel = np.array([[0, 0, 1, 1], [1, 1, 1, 1.0]])
    Lsel = np.array([[1, 1, 1, 1], [3, 3, 3, 3.0]])
    ps = C.PolicySet("p", Qsel, Lsel, ["cheap", "big"])
    q, l, info = C.mixture_at_latency(ps, 2.0)
    assert abs(l.mean() - 2.0) < 1e-9 and abs(info["mix"] - 0.5) < 1e-9
    assert abs(q.mean() - 0.75) < 1e-9


def test_permutation_and_holm():
    rng = np.random.default_rng(0)
    assert paired_permutation_pvalue(rng.normal(0.5, 1, 400), n_perm=2000) < 0.01
    assert paired_permutation_pvalue(rng.normal(0.0, 1, 400), n_perm=2000) > 0.01
    adj = holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["b"] - 0.04) < 1e-12 and adj["c"] == 0.5


def _run(data, pool, B=200):
    tr, va, te = split_indices(len(data), seed=1)
    return run_comparison(data.subset(tr), data.subset(va), data.subset(te), pool, default_specs(fast=True), B=B)


def test_planted_signal_is_detected():
    data, pool = make_synthetic(n=2400, seed=3)
    res = _run(data, pool)
    s = res["summary"]
    assert s["knn"]["gain_vs_no_routing"] > 0.01
    assert s["knn"]["gain_vs_no_routing_ci"][0] > 0
    assert res["oracle_auc"] >= max(v["auc"] for v in s.values()) - 1e-9


def test_shuffled_labels_give_no_gain():
    data, pool = make_synthetic(n=2400, seed=4)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(data))
    data.Q = data.Q[perm]
    data.T = data.T[perm]
    data.L = data.L[perm]
    res = _run(data, pool)
    lo, hi = res["summary"]["knn"]["gain_vs_no_routing_ci"]
    assert lo < 0.01  # no reliable gain once prompt->label correspondence is destroyed
