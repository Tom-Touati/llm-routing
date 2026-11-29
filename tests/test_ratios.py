import numpy as np

from llm_router.eval.ratios import ratios, target_arm


def test_target_is_cheapest_satisfactory_else_cheapest_best():
    Q = np.array([[0, 1, 1], [0, 0, 0], [0.5, 0.6, 0.6]])
    L = np.array([[1, 2, 5], [1, 2, 5], [1, 2, 5]], float)
    assert target_arm(Q, L, 1.0).tolist() == [1, 0, 1]


def test_ratios_toy():
    Q = np.array([[0, 1, 1], [1, 1, 1]], float)
    L = np.array([[1, 2, 5], [1, 2, 5]], float)
    r = ratios(Q, L, choice=np.array([2, 0]), arm_ids=["s", "m", "l"], params_b=[1, 2, 4], B=50)
    assert abs(r["quality_vs_heavy"]["value"] - 1.0) < 1e-9      # 2 / 2
    assert abs(r["quality_vs_target"]["value"] - 1.0) < 1e-9     # targets: m (1), s (1)
    assert abs(r["latency_vs_target"]["value"] - 6 / 3) < 1e-9   # (5 + 1) / (2 + 1)
    assert r["routed_is_target"] == 0.5 and r["share_unsatisfiable"] == 0.0
