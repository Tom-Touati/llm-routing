# Results (test)

Arms: arm0, arm1, arm2, arm3. Prompts: train 2099, val 452, eval 449 (0 near-duplicates removed). Quality source: auto+judge.

**Selected learned router (on validation): MLP. Strongest basic router (on validation): Keyword rules.**

![curves](curves.png)

## Router families (eval split)

| family | AUC | 95% CI | gain vs no routing | gain vs strongest basic | 95% CI | gap to oracle recovered |
|---|---|---|---|---|---|---|
| MLP | 0.7747 | [+0.748, +0.802] | +0.0259 | +0.0023 | [-0.011, +0.018] | 12.9% |
| Keyword rules | 0.7724 | [+0.748, +0.799] | +0.0236 | +0.0000 | [+0.000, +0.000] | 11.8% |
| Ensemble | 0.7716 | [+0.748, +0.800] | +0.0228 | -0.0008 | [-0.012, +0.009] | 11.4% |
| Matrix factorisation | 0.7711 | [+0.745, +0.799] | +0.0222 | -0.0013 | [-0.014, +0.009] | 11.1% |
| Logistic (embeddings) | 0.7710 | [+0.742, +0.801] | +0.0222 | -0.0014 | [-0.014, +0.011] | 11.1% |
| Length heuristic | 0.7687 | [+0.741, +0.798] | +0.0199 | -0.0037 | [-0.014, +0.009] | 10.0% |
| kNN | 0.7618 | [+0.733, +0.792] | +0.0130 | -0.0106 | [-0.026, +0.006] | 6.5% |
| Category (gold labels) (not deployable) | 0.7531 | [+0.731, +0.778] | +0.0042 | -0.0193 | [-0.028, -0.010] | 2.1% |
| Semantic category | 0.7531 | [+0.731, +0.778] | +0.0042 | -0.0193 | [-0.028, -0.010] | 2.1% |
| No routing (arm averages) | 0.7489 | [+0.722, +0.774] | +0.0000 | -0.0236 | [-0.043, -0.002] | 0.0% |
| Logprob cascade | 0.6857 | [+0.648, +0.720] | -0.0632 | -0.0867 | [-0.112, -0.061] | -31.6% |
| Oracle | 0.9487 | | | | | 100% |

## Matched-latency comparisons vs the strongest basic router

| router | at latency of | quality | basic | diff | 95% CI | dz | p (Holm) |
|---|---|---|---|---|---|---|---|
| No routing (arm averages) | arm1 (6.0s) | 0.706 | 0.716 | -0.010 | [-0.040, +0.022] | -0.03 | 1.0000 |
| kNN | arm1 (6.0s) | 0.702 | 0.716 | -0.014 | [-0.047, +0.015] | -0.04 | 1.0000 |
| MLP | arm1 (6.0s) | 0.705 | 0.716 | -0.011 | [-0.041, +0.018] | -0.03 | 1.0000 |
| Ensemble | arm1 (6.0s) | 0.702 | 0.716 | -0.015 | [-0.042, +0.012] | -0.04 | 1.0000 |
| Logprob cascade | arm1 (6.0s) | 0.593 | 0.716 | -0.123 | [-0.168, -0.071] | -0.23 | 0.0015 |
| No routing (arm averages) | arm2 (8.9s) | 0.736 | 0.754 | -0.018 | [-0.062, +0.022] | -0.04 | 1.0000 |
| kNN | arm2 (8.9s) | 0.747 | 0.754 | -0.007 | [-0.042, +0.027] | -0.02 | 1.0000 |
| MLP | arm2 (8.9s) | 0.769 | 0.754 | +0.015 | [-0.020, +0.053] | 0.04 | 1.0000 |
| Ensemble | arm2 (8.9s) | 0.769 | 0.754 | +0.015 | [-0.015, +0.050] | 0.04 | 1.0000 |
| Logprob cascade | arm2 (8.9s) | 0.661 | 0.754 | -0.094 | [-0.129, -0.049] | -0.18 | 0.0087 |
| No routing (arm averages) | arm3 (19.8s) | 0.849 | 0.849 | +0.000 | [-0.013, +0.013] | 0.00 | 1.0000 |
| kNN | arm3 (19.8s) | 0.833 | 0.849 | -0.016 | [-0.036, +0.005] | -0.08 | 1.0000 |
| MLP | arm3 (19.8s) | 0.846 | 0.849 | -0.002 | [-0.009, +0.000] | -0.05 | 1.0000 |
| Ensemble | arm3 (19.8s) | 0.846 | 0.849 | -0.002 | [-0.011, +0.007] | -0.02 | 1.0000 |
| Logprob cascade | arm3 (19.8s) | 0.792 | 0.849 | -0.056 | [-0.092, -0.029] | -0.16 | 0.0112 |

Latency needed to match the best single arm (quality 0.849 at 19.8s): No routing (arm averages) 19.8s (0% saved), Keyword rules 17.2s (13% saved), MLP 17.1s (14% saved), Logprob cascade 37.6s (-90% saved), Oracle 3.7s (81% saved)

## Per use case

![per use case](per_use_case.png)

## Modes

![modes](modes.png)

| mode | ours quality | ours latency | basic quality | basic latency | ours within budget | basic within budget |
|---|---|---|---|---|---|---|
| fast | 0.628 | 4.3s | 0.706 | 6.0s | 96% | 73% |
| balanced | 0.784 | 9.9s | 0.800 | 12.0s |  |  |
| accurate | 0.846 | 17.5s | 0.849 | 17.2s |  |  |
| deep | 0.846 | 17.5s | 0.849 | 17.2s |  |  |

## Regret at the balanced operating point

Ours: worse than always-largest on 10.0% of prompts, better on 3.6%; quality -0.065 vs always-largest at 50% less latency.

## Robustness

Repeated splits (gain vs strongest basic): +0.0175, +0.0091, +0.0055, +0.0157

Shuffled-label control: gain vs no routing +0.0084 CI [-0.005, +0.024] (should include 0).

Latency-model ablation: AUC 0.7747 with the prompt-aware length model vs 0.7738 with per-arm averages.

![learning curve](learning_curve.png)

![leave one use case out](louco.png)

## Headroom (eval split)

| use case | n | best single | oracle | oracle gain |
|---|---|---|---|---|
| analyst | 72 | 0.792 | 0.931 | +0.139 |
| developer | 72 | 0.875 | 0.972 | +0.097 |
| general_knowledge | 76 | 0.763 | 0.961 | +0.197 |
| summarization | 71 | 0.887 | 0.972 | +0.085 |
| tool_calling | 80 | 0.863 | 0.975 | +0.112 |
| triage_extraction | 78 | 0.910 | 0.974 | +0.064 |
| ALL | 449 | 0.849 | 0.964 | +0.116 |