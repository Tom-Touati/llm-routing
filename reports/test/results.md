# Results (test)

Arms: qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen2.5-coder-1.5b, granite-4.2-3b. Prompts: train 2398, val 478, eval 479 (71 near-duplicates removed). Quality source: auto+judge.

**Selected learned router (on validation): cluster. Pre-registered rival: Topic routing (trained)** (strongest basic on validation: Arch-Router topics (published)).

![curves](curves.png)

## Router families (eval split)

| family | AUC | 95% CI | gain vs no routing | gain vs rival | 95% CI | gap to oracle recovered |
|---|---|---|---|---|---|---|
| kNN + topic prior | 0.6313 | [+0.598, +0.667] | +0.0213 | +0.0101 | [+0.000, +0.020] | 11.6% |
| Ensemble | 0.6261 | [+0.591, +0.660] | +0.0161 | +0.0050 | [-0.007, +0.017] | 8.8% |
| cluster | 0.6229 | [+0.587, +0.659] | +0.0129 | +0.0018 | [-0.008, +0.011] | 7.0% |
| Topic routing (trained) | 0.6211 | [+0.586, +0.656] | +0.0112 | +0.0000 | [+0.000, +0.000] | 6.1% |
| Topic routing (true topics, upper bound) (not deployable) | 0.6201 | [+0.585, +0.655] | +0.0101 | -0.0010 | [-0.010, +0.008] | 5.5% |
| topic_plus | 0.6167 | [+0.580, +0.652] | +0.0068 | -0.0044 | [-0.016, +0.006] | 3.7% |
| Arch-Router topics (published) | 0.6164 | [+0.582, +0.651] | +0.0065 | -0.0047 | [-0.014, +0.004] | 3.5% |
| MLP | 0.6160 | [+0.581, +0.652] | +0.0060 | -0.0052 | [-0.021, +0.010] | 3.3% |
| Rules: keywords | 0.6125 | [+0.576, +0.647] | +0.0025 | -0.0087 | [-0.020, +0.002] | 1.4% |
| Topic routing (zero-shot) | 0.6121 | [+0.576, +0.647] | +0.0021 | -0.0090 | [-0.019, +0.000] | 1.1% |
| Rules: prompt length | 0.6104 | [+0.574, +0.645] | +0.0005 | -0.0107 | [-0.019, -0.003] | 0.3% |
| No routing (arm averages) | 0.6100 | [+0.574, +0.645] | +0.0000 | -0.0112 | [-0.020, -0.004] | 0.0% |
| Matrix factorisation | 0.6062 | [+0.568, +0.644] | -0.0038 | -0.0150 | [-0.031, +0.001] | -2.1% |
| Logprob cascade | 0.5209 | [+0.480, +0.559] | -0.0891 | -0.1003 | [-0.126, -0.073] | -48.6% |
| RouteLLM BERT (published) | 0.5086 | [+0.468, +0.550] | -0.1014 | -0.1125 | [-0.147, -0.082] | -55.3% |
| Oracle | 0.7934 | | | | | 100% |

## Matched-latency comparisons vs the rival

| router | at latency of | quality | rival | diff | 95% CI | dz | p (Holm) |
|---|---|---|---|---|---|---|---|
| Rules: keywords | qwen3-1.7b (12.2s) | 0.562 | 0.567 | -0.005 | [-0.024, +0.013] | -0.02 | 1.0000 |
| Topic routing (true topics, upper bound) | qwen3-1.7b (12.2s) | 0.567 | 0.567 | -0.000 | [-0.018, +0.018] | -0.00 | 1.0000 |
| RouteLLM BERT (published) | qwen3-1.7b (12.2s) | 0.498 | 0.567 | -0.070 | [-0.116, -0.031] | -0.14 | 0.0950 |
| Arch-Router topics (published) | qwen3-1.7b (12.2s) | 0.557 | 0.567 | -0.011 | [-0.026, +0.004] | -0.06 | 1.0000 |
| kNN + topic prior | qwen3-1.7b (12.2s) | 0.584 | 0.567 | +0.016 | [-0.008, +0.036] | 0.07 | 1.0000 |
| cluster | qwen3-1.7b (12.2s) | 0.575 | 0.567 | +0.007 | [-0.016, +0.025] | 0.03 | 1.0000 |
| Ensemble | qwen3-1.7b (12.2s) | 0.576 | 0.567 | +0.009 | [-0.015, +0.031] | 0.03 | 1.0000 |
| Logprob cascade | qwen3-1.7b (12.2s) | 0.454 | 0.567 | -0.113 | [-0.156, -0.074] | -0.24 | 0.0028 |
| Rules: keywords | qwen3-4b (28.7s) | 0.676 | 0.690 | -0.015 | [-0.028, -0.003] | -0.10 | 1.0000 |
| Topic routing (true topics, upper bound) | qwen3-4b (28.7s) | 0.689 | 0.690 | -0.001 | [-0.018, +0.016] | -0.01 | 1.0000 |
| RouteLLM BERT (published) | qwen3-4b (28.7s) | 0.528 | 0.690 | -0.162 | [-0.197, -0.131] | -0.41 | 0.0028 |
| Arch-Router topics (published) | qwen3-4b (28.7s) | 0.687 | 0.690 | -0.003 | [-0.020, +0.013] | -0.02 | 1.0000 |
| kNN + topic prior | qwen3-4b (28.7s) | 0.694 | 0.690 | +0.003 | [-0.011, +0.019] | 0.02 | 1.0000 |
| cluster | qwen3-4b (28.7s) | 0.680 | 0.690 | -0.011 | [-0.028, +0.003] | -0.06 | 1.0000 |
| Ensemble | qwen3-4b (28.7s) | 0.685 | 0.690 | -0.006 | [-0.020, +0.010] | -0.03 | 1.0000 |
| Logprob cascade | qwen3-4b (28.7s) | 0.589 | 0.690 | -0.102 | [-0.134, -0.072] | -0.29 | 0.0028 |
| Rules: keywords | qwen2.5-coder-1.5b (11.3s) | 0.543 | 0.557 | -0.014 | [-0.032, +0.004] | -0.06 | 1.0000 |
| Topic routing (true topics, upper bound) | qwen2.5-coder-1.5b (11.3s) | 0.556 | 0.557 | -0.001 | [-0.021, +0.018] | -0.00 | 1.0000 |
| RouteLLM BERT (published) | qwen2.5-coder-1.5b (11.3s) | 0.493 | 0.557 | -0.065 | [-0.110, -0.023] | -0.13 | 0.1911 |
| Arch-Router topics (published) | qwen2.5-coder-1.5b (11.3s) | 0.550 | 0.557 | -0.008 | [-0.022, +0.006] | -0.05 | 1.0000 |
| kNN + topic prior | qwen2.5-coder-1.5b (11.3s) | 0.567 | 0.557 | +0.009 | [-0.013, +0.029] | 0.04 | 1.0000 |
| cluster | qwen2.5-coder-1.5b (11.3s) | 0.559 | 0.557 | +0.002 | [-0.021, +0.021] | 0.01 | 1.0000 |
| Ensemble | qwen2.5-coder-1.5b (11.3s) | 0.567 | 0.557 | +0.010 | [-0.014, +0.032] | 0.04 | 1.0000 |
| Logprob cascade | qwen2.5-coder-1.5b (11.3s) | 0.449 | 0.557 | -0.109 | [-0.150, -0.066] | -0.22 | 0.0052 |
| Rules: keywords | granite-4.2-3b (35.7s) | 0.676 | 0.690 | -0.015 | [-0.028, -0.003] | -0.10 | 1.0000 |
| Topic routing (true topics, upper bound) | granite-4.2-3b (35.7s) | 0.689 | 0.690 | -0.001 | [-0.018, +0.016] | -0.01 | 1.0000 |
| RouteLLM BERT (published) | granite-4.2-3b (35.7s) | 0.528 | 0.690 | -0.162 | [-0.197, -0.131] | -0.41 | 0.0028 |
| Arch-Router topics (published) | granite-4.2-3b (35.7s) | 0.687 | 0.690 | -0.003 | [-0.020, +0.013] | -0.02 | 1.0000 |
| kNN + topic prior | granite-4.2-3b (35.7s) | 0.694 | 0.690 | +0.003 | [-0.011, +0.019] | 0.02 | 1.0000 |
| cluster | granite-4.2-3b (35.7s) | 0.680 | 0.690 | -0.011 | [-0.028, +0.003] | -0.06 | 1.0000 |
| Ensemble | granite-4.2-3b (35.7s) | 0.685 | 0.690 | -0.006 | [-0.020, +0.010] | -0.03 | 1.0000 |
| Logprob cascade | granite-4.2-3b (35.7s) | 0.652 | 0.690 | -0.039 | [-0.061, -0.018] | -0.16 | 0.0306 |

Latency needed to match the best single arm (quality 0.690 at 28.7s): No routing (arm averages) 28.3s (1% saved), Topic routing (trained) 28.3s (1% saved), Logprob cascade 46.0s (-60% saved), Oracle 6.4s (78% saved)

## Per use case

![per use case](per_use_case.png)

## Modes

![modes](modes.png)

| mode | ours quality | ours latency | topic quality | topic latency | ours within budget | topic within budget |
|---|---|---|---|---|---|---|
| fast | 0.463 | 7.9s | 0.459 | 8.5s | 86% | 77% |
| balanced | 0.595 | 13.2s | 0.555 | 11.1s |  |  |
| accurate | 0.680 | 28.3s | 0.690 | 28.6s |  |  |
| deep | 0.672 | 29.5s | 0.671 | 29.7s |  |  |

## Regret at the balanced operating point

Ours: worse than always-largest on 16.5% of prompts, better on 6.3%; quality -0.096 vs always-largest at 54% less latency.

## Robustness

Repeated splits (gain vs rival): +0.0128, +0.0092, +0.0065, -0.0006

Shuffled-label control: gain vs no routing +0.0035 CI [-0.001, +0.009] (should include 0).

Latency-model ablation: AUC 0.6229 with the prompt-aware length model vs 0.6257 with per-arm averages.

![learning curve](learning_curve.png)

![leave one use case out](louco.png)

## Headroom (eval split)

| use case | n | best single | oracle | oracle gain |
|---|---|---|---|---|
| analyst | 74 | 0.730 | 0.811 | +0.081 |
| developer | 68 | 0.574 | 0.676 | +0.103 |
| drafting_rewriting | 65 | 0.815 | 0.904 | +0.088 |
| general_knowledge | 77 | 0.597 | 0.766 | +0.169 |
| knowledge_qa_context | 46 | 0.752 | 0.909 | +0.157 |
| summarization | 57 | 0.798 | 0.908 | +0.110 |
| tool_calling | 58 | 0.586 | 0.690 | +0.103 |
| triage_extraction | 34 | 0.760 | 0.849 | +0.089 |
| ALL | 479 | 0.690 | 0.806 | +0.116 |