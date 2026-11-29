# Evaluation framework: fresh__fine_resid_knn

**Evidence: fresh test (second wave, near-duplicates of training removed), routers trained as in the pre-registered run; descriptive analysis after the pre-registered result.**

1584 questions, 5 models, quality = auto-graders; source: reports/eval_framework/decisions/fresh__fine_resid_knn.jsonl

## Routing ratios (src/llm_router/eval/ratios.py; ratios of sums, 95% bootstrap CI stratified by use case)

- R1 `quality_vs_heavy`: routed quality / always-heaviest quality (> 1 beats the heaviest model)
- R2 `quality_vs_target`: routed quality / quality of the cheapest satisfactory model per question
- R3 `latency_vs_target`: routed latency / latency of that cheapest satisfactory model (1 = no wasted time)

| policy | R1 quality vs heaviest | quality vs best single | R2 quality vs target | R3 latency vs target | latency vs heaviest | routed = target |
|---|---|---|---|---|---|---|
| fast | 0.708 [0.675, 0.741] | 0.708 [0.675, 0.741] | 0.590 [0.562, 0.615] | 0.771 [0.704, 0.842] | 0.264 [0.248, 0.281] | 0.38 |
| balanced | 0.889 [0.864, 0.915] | 0.889 [0.864, 0.915] | 0.740 [0.716, 0.765] | 1.455 [1.352, 1.565] | 0.498 [0.480, 0.517] | 0.21 |
| accurate | 0.997 [0.986, 1.008] | 0.997 [0.986, 1.008] | 0.831 [0.811, 0.853] | 2.809 [2.644, 2.987] | 0.962 [0.951, 0.973] | 0.07 |
| always_qwen3-0.6b | 0.602 [0.572, 0.634] | 0.602 [0.572, 0.634] | 0.501 [0.476, 0.526] | 0.453 [0.424, 0.478] | 0.155 [0.150, 0.160] | 0.57 |
| always_qwen3-1.7b | 0.834 [0.807, 0.865] | 0.834 [0.807, 0.865] | 0.695 [0.672, 0.721] | 1.178 [1.117, 1.243] | 0.403 [0.396, 0.411] | 0.11 |
| always_qwen3-4b | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.833 [0.815, 0.858] | 2.919 [2.746, 3.087] | 1.000 [1.000, 1.000] | 0.07 |
| always_qwen2.5-coder-1.5b | 0.742 [0.712, 0.776] | 0.742 [0.712, 0.776] | 0.618 [0.592, 0.645] | 1.143 [1.066, 1.212] | 0.391 [0.380, 0.402] | 0.20 |
| always_granite-4.2-3b | 0.886 [0.853, 0.915] | 0.886 [0.853, 0.915] | 0.738 [0.713, 0.764] | 4.186 [3.917, 4.429] | 1.434 [1.391, 1.479] | 0.05 |

Heaviest arm qwen3-4b, best single arm qwen3-4b; no model satisfactory on 21% of questions; target share: qwen3-0.6b 57%, qwen3-1.7b 11%, qwen3-4b 7%, qwen2.5-coder-1.5b 20%, granite-4.2-3b 5%

## Outcome per question (vs the cheapest satisfactory model)

| mode | on target | overpaid (as good or better, slower) | underpowered (worse than target) |
|---|---|---|---|
| fast | 38% | 29% | 33% |
| balanced | 21% | 58% | 21% |
| accurate | 7% | 79% | 14% |

## Where the router loses to the reference (reports/eval_framework/decisions/fresh__topic_trained.jsonl)

Paired per question: reference minus router quality (`quality_loss`), and the same plus the mode's lam x extra seconds (`utility_loss`). Flagged when the slice mean is > 0 at Holm-corrected p < 0.05 (240 tests). `swap` slices are the questions where the two routers chose differently (reference->router).

| mode | slice | n | metric | mean loss [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| fast | chosen_arm=qwen3-0.6b | 829 | quality_loss | +0.036 [+0.019, +0.055] | 0.0102 |
| fast | chosen_arm=qwen3-0.6b | 829 | utility_loss | +0.034 [+0.016, +0.052] | 0.0234 |
| fast | swap=qwen3-1.7b->qwen3-0.6b | 118 | quality_loss | +0.162 [+0.079, +0.254] | 0.0412 |
| balanced | swap=qwen3-4b->qwen3-1.7b | 149 | quality_loss | +0.114 [+0.054, +0.181] | 0.046 |

## Difficulty map: slices where the router's own regret is higher than elsewhere (280 tests)

Regret vs the oracle and vs the cheapest satisfactory model, and latency wasted vs that model; slice mean minus the rest, Holm-corrected. Hard slices show up here for every router; compare routers on the paired table above.

| mode | slice | n | metric | inside | outside | diff [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| accurate | length_tercile=long | 528 | latency_waste_s | 23.757 | 11.805 | +11.952 [+10.129, +13.803] | 8.21e-34 |
| accurate | source=hotpotqa_distractor | 127 | latency_waste_s | 30.418 | 14.513 | +15.905 [+13.222, +18.642] | 4.75e-30 |
| fast | length_tercile=short | 534 | latency_waste_s | 2.996 | -4.540 | +7.536 [+6.184, +9.093] | 1.32e-23 |
| balanced | use_case=general_knowledge | 494 | latency_waste_s | 9.018 | 1.678 | +7.340 [+5.584, +9.064] | 3.93e-16 |
| fast | use_case=general_knowledge | 494 | latency_waste_s | 2.791 | -4.170 | +6.961 [+5.400, +8.581] | 4.47e-15 |
| balanced | source=mmlu | 245 | latency_waste_s | 12.417 | 2.421 | +9.996 [+7.361, +12.477] | 2.96e-12 |
| fast | source=squad_v1 | 37 | latency_waste_s | 0.791 | -2.066 | +2.857 [+2.012, +3.659] | 2.06e-09 |
| fast | chosen_arm=qwen3-0.6b | 829 | regret_oracle | 0.394 | 0.247 | +0.147 [+0.104, +0.191] | 1.44e-08 |
| fast | chosen_arm=qwen3-0.6b | 829 | regret_target | 0.393 | 0.247 | +0.146 [+0.103, +0.190] | 1.8e-08 |
| fast | source=triviaqa_nocontext | 151 | latency_waste_s | 1.735 | -2.393 | +4.128 [+2.871, +5.494] | 6.93e-08 |
| fast | density_tercile=sparse | 528 | latency_waste_s | 0.869 | -3.434 | +4.302 [+2.850, +5.798] | 5.9e-07 |
| balanced | length_tercile=short | 534 | latency_waste_s | 6.769 | 2.543 | +4.226 [+2.785, +5.671] | 6.9e-07 |
| accurate | source=finqa | 55 | latency_waste_s | 33.088 | 15.166 | +17.922 [+10.768, +23.980] | 7.97e-06 |
| fast | source=finqa | 55 | regret_target | 0.655 | 0.312 | +0.343 [+0.210, +0.470] | 1.71e-05 |
| fast | source=finqa | 55 | regret_oracle | 0.655 | 0.312 | +0.342 [+0.207, +0.475] | 1.84e-05 |
| fast | source=squad_v2 | 46 | latency_waste_s | 0.520 | -2.075 | +2.595 [+1.572, +3.595] | 3.27e-05 |
| balanced | source=arc_challenge | 98 | latency_waste_s | 11.089 | 3.498 | +7.591 [+4.745, +10.609] | 7.11e-05 |
| fast | length_tercile=long | 528 | regret_oracle | 0.405 | 0.284 | +0.121 [+0.071, +0.170] | 0.000129 |
| fast | length_tercile=long | 528 | regret_target | 0.403 | 0.284 | +0.119 [+0.073, +0.168] | 0.000199 |
| fast | use_case=analyst | 217 | regret_target | 0.465 | 0.301 | +0.165 [+0.093, +0.235] | 0.000472 |
| fast | use_case=analyst | 217 | regret_oracle | 0.465 | 0.302 | +0.164 [+0.091, +0.236] | 0.000537 |
| accurate | use_case=knowledge_qa_context | 210 | latency_waste_s | 20.487 | 15.071 | +5.416 [+3.221, +7.853] | 0.000602 |
| fast | source=arc_challenge | 98 | latency_waste_s | 4.094 | -2.401 | +6.495 [+3.775, +9.641] | 0.000747 |
| balanced | length_tercile=long | 528 | regret_oracle | 0.271 | 0.173 | +0.098 [+0.054, +0.141] | 0.000989 |
| fast | source=mmlu | 245 | latency_waste_s | 2.920 | -2.900 | +5.820 [+3.340, +8.480] | 0.00106 |
| accurate | density_tercile=mid | 528 | latency_waste_s | 18.611 | 14.377 | +4.234 [+2.149, +6.036] | 0.00117 |
| balanced | length_tercile=long | 528 | regret_target | 0.269 | 0.173 | +0.096 [+0.054, +0.140] | 0.00155 |
| accurate | use_case=drafting_rewriting | 22 | latency_waste_s | 46.392 | 15.358 | +31.034 [+17.573, +44.665] | 0.0016 |
| accurate | source=ifeval | 22 | latency_waste_s | 46.392 | 15.358 | +31.034 [+17.065, +45.282] | 0.0016 |
| accurate | use_case=analyst | 217 | latency_waste_s | 20.449 | 15.049 | +5.400 [+2.720, +8.283] | 0.00716 |

Plain-language patterns for these slices: patterns.md (written by an agent from flagged_samples.jsonl).

## Sanity checks

| check | status | value | detail |
|---|---|---|---|
| no train/test id overlap | PASS | 0 | 4865 training ids |
| no near-duplicates of training in test (cos >= 0.95) | PASS | 0 | max similarity 0.950, median 0.780 |
| oracle >= router >= worst arm [fast] | PASS | 0.4649 | oracle 0.7892, worst arm 0.3951 |
| oracle >= router >= worst arm [balanced] | PASS | 0.5837 | oracle 0.7892, worst arm 0.3951 |
| oracle >= router >= worst arm [accurate] | PASS | 0.6549 | oracle 0.7892, worst arm 0.3951 |
| always-arm means reproduce the label files | PASS | 0.0 | 5 arms compared (auto-graded rows) |
| mode ordering: latency non-decreasing | PASS | [6.73, 12.7, 24.52] | fast <= balanced <= accurate |
| mode ordering: quality non-decreasing | PASS | [0.4649, 0.5837, 0.6549] | fast <= balanced <= accurate (0.005 tolerance) |
| choice distribution not degenerate [fast] | PASS | {"qwen3-0.6b": 0.523, "qwen3-1.7b": 0.218, "qwen3-4b": 0.073, "qwen2.5-coder-1.5b": 0.16, "granite-4.2-3b": 0.025} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [balanced] | PASS | {"qwen3-0.6b": 0.135, "qwen3-1.7b": 0.29, "qwen3-4b": 0.312, "qwen2.5-coder-1.5b": 0.193, "granite-4.2-3b": 0.069} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [accurate] | PASS | {"qwen3-0.6b": 0.0, "qwen3-1.7b": 0.039, "qwen3-4b": 0.852, "qwen2.5-coder-1.5b": 0.011, "granite-4.2-3b": 0.098} | max share < 0.95 and >= 2 arms above 5% |
| calibration: expected calibration error < 0.10 | PASS | 0.0262 | slope 1.13; reliability (pred, real, n): (0.09,0.11,18), (0.16,0.14,175), (0.26,0.22,369), (0.36,0.32,985), (0.46,0.47,1769), (0.54,0.57,2422), (0.64,0.66,1206), (0.74,0.76,721), (0.84,0.90,249), (0.92,0.83,6) |
| relative prediction carries signal (corr of within-question deviations > 0) | PASS | 0.2926 | correlation of pred_q - row mean with true_q - row mean |
| predicted latency calibrated [qwen3-0.6b] | PASS | 1.02 | median realised/predicted; when chosen, per mode: fast 1.02, balanced 1.04 |
| predicted latency calibrated [qwen3-1.7b] | PASS | 1.02 | median realised/predicted; when chosen, per mode: fast 1.16, balanced 1.06, accurate 1.01 |
| predicted latency calibrated [qwen3-4b] | PASS | 1.01 | median realised/predicted; when chosen, per mode: fast 0.71, balanced 1.19, accurate 1.02 |
| predicted latency calibrated [qwen2.5-coder-1.5b] | PASS | 1.0 | median realised/predicted; when chosen, per mode: fast 0.99, balanced 1.00, accurate 1.07 |
| predicted latency calibrated [granite-4.2-3b] | FAIL | 1.11 | median realised/predicted; when chosen, per mode: fast 5.52, balanced 1.01, accurate 1.00 |
| graders give 1.0 to the gold answer | PASS | 1.0 | 1540 questions with a formattable gold answer |
| CPU decode speed decreases with model size | PASS | {"qwen3-0.6b": 23.72, "qwen2.5-coder-1.5b": 14.1, "qwen3-1.7b": 11.28, "granite-4.2-3b": 6.26, "qwen3-4b": 5.26} | params_b ascending |
| mean realised latency per arm (CPU profile x actual tokens) | INFO | {"qwen3-0.6b": 3.96, "qwen3-1.7b": 10.28, "qwen3-4b": 25.48, "qwen2.5-coder-1.5b": 9.97, "granite-4.2-3b": 36.53} | not required to be monotone: an arm that writes longer answers is slower than a bigger one |
| router overhead | n/a | null | no route_ms in decisions (use --engine) |
| shuffled-label control: fine_resid_knn gain vs topic ~0 | PASS | -0.0001 | CI [-0.0048, +0.0049] with labels shuffled within use case (development CV); real labels +0.0099 |
| best-of-3 judge position bias | n/a | null | no runs/judge_best3 file yet |
