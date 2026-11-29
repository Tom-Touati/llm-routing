# Evaluation framework: dev_cv__cluster

**Evidence: development CV, includes the original test items.**

2886 questions, 5 models, quality = auto-graders; source: reports/eval_framework/decisions/cv5_all__cluster.jsonl

## Routing ratios (src/llm_router/eval/ratios.py; ratios of sums, 95% bootstrap CI stratified by use case)

- R1 `quality_vs_heavy`: routed quality / always-heaviest quality (> 1 beats the heaviest model)
- R2 `quality_vs_target`: routed quality / quality of the cheapest satisfactory model per question
- R3 `latency_vs_target`: routed latency / latency of that cheapest satisfactory model (1 = no wasted time)

| policy | R1 quality vs heaviest | quality vs best single | R2 quality vs target | R3 latency vs target | latency vs heaviest | routed = target |
|---|---|---|---|---|---|---|
| fast | 0.693 [0.670, 0.715] | 0.693 [0.670, 0.715] | 0.577 [0.558, 0.597] | 0.716 [0.676, 0.761] | 0.257 [0.246, 0.267] | 0.38 |
| balanced | 0.874 [0.853, 0.895] | 0.874 [0.853, 0.895] | 0.727 [0.710, 0.744] | 1.273 [1.212, 1.336] | 0.456 [0.442, 0.469] | 0.21 |
| accurate | 1.003 [0.994, 1.013] | 1.003 [0.994, 1.013] | 0.835 [0.820, 0.851] | 2.764 [2.654, 2.870] | 0.991 [0.985, 0.996] | 0.08 |
| always_qwen3-0.6b | 0.589 [0.565, 0.606] | 0.589 [0.565, 0.606] | 0.490 [0.470, 0.504] | 0.471 [0.453, 0.488] | 0.169 [0.165, 0.172] | 0.53 |
| always_qwen3-1.7b | 0.845 [0.817, 0.867] | 0.845 [0.817, 0.867] | 0.704 [0.683, 0.721] | 1.199 [1.152, 1.248] | 0.430 [0.423, 0.436] | 0.14 |
| always_qwen3-4b | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.833 [0.819, 0.847] | 2.790 [2.678, 2.902] | 1.000 [1.000, 1.000] | 0.07 |
| always_qwen2.5-coder-1.5b | 0.725 [0.705, 0.748] | 0.725 [0.705, 0.748] | 0.604 [0.588, 0.624] | 1.087 [1.035, 1.130] | 0.389 [0.381, 0.398] | 0.20 |
| always_granite-4.2-3b | 0.908 [0.884, 0.931] | 0.908 [0.884, 0.931] | 0.756 [0.738, 0.774] | 3.453 [3.294, 3.573] | 1.237 [1.215, 1.270] | 0.06 |

Heaviest arm qwen3-4b, best single arm qwen3-4b; no model satisfactory on 22% of questions; target share: qwen3-0.6b 53%, qwen3-1.7b 14%, qwen3-4b 7%, qwen2.5-coder-1.5b 20%, granite-4.2-3b 6%

## Outcome per question (vs the cheapest satisfactory model)

| mode | on target | overpaid (as good or better, slower) | underpowered (worse than target) |
|---|---|---|---|
| fast | 38% | 25% | 37% |
| balanced | 21% | 54% | 25% |
| accurate | 8% | 77% | 15% |

## Where the router loses to the reference (reports/eval_framework/decisions/cv5_all__topic_trained.jsonl)

Paired per question: reference minus router quality (`quality_loss`), and the same plus the mode's lam x extra seconds (`utility_loss`). Flagged when the slice mean is > 0 at Holm-corrected p < 0.05 (240 tests). `swap` slices are the questions where the two routers chose differently (reference->router).

| mode | slice | n | metric | mean loss [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| fast | use_case=developer | 463 | quality_loss | +0.099 [+0.069, +0.130] | 3.9e-08 |
| fast | use_case=developer | 463 | utility_loss | +0.098 [+0.068, +0.131] | 5.41e-08 |
| fast | source=mbpp | 259 | quality_loss | +0.158 [+0.112, +0.208] | 1.02e-07 |
| fast | chosen_arm=qwen3-0.6b | 1797 | quality_loss | +0.041 [+0.027, +0.055] | 1.33e-07 |
| fast | source=mbpp | 259 | utility_loss | +0.157 [+0.107, +0.211] | 1.39e-07 |
| fast | chosen_arm=qwen3-0.6b | 1797 | utility_loss | +0.038 [+0.024, +0.052] | 2.83e-06 |
| fast | length_tercile=short | 968 | quality_loss | +0.068 [+0.041, +0.092] | 9.99e-06 |
| fast | length_tercile=short | 968 | utility_loss | +0.066 [+0.041, +0.091] | 2.14e-05 |
| balanced | source=liquid_structured_extraction | 130 | quality_loss | +0.111 [+0.070, +0.155] | 0.000126 |
| balanced | chosen_arm=qwen3-0.6b | 475 | quality_loss | +0.064 [+0.037, +0.090] | 0.000325 |
| balanced | swap=qwen3-1.7b->qwen3-0.6b | 230 | quality_loss | +0.122 [+0.071, +0.172] | 0.000703 |
| fast | swap=qwen2.5-coder-1.5b->qwen3-0.6b | 331 | quality_loss | +0.130 [+0.073, +0.187] | 0.000942 |
| fast | swap=qwen3-1.7b->qwen3-0.6b | 291 | quality_loss | +0.108 [+0.060, +0.154] | 0.000942 |
| fast | density_tercile=mid | 962 | quality_loss | +0.049 [+0.027, +0.072] | 0.00362 |
| fast | swap=qwen2.5-coder-1.5b->qwen3-0.6b | 331 | utility_loss | +0.121 [+0.061, +0.179] | 0.0041 |
| fast | density_tercile=mid | 962 | utility_loss | +0.047 [+0.025, +0.069] | 0.00761 |
| fast | swap=qwen3-1.7b->qwen3-0.6b | 291 | utility_loss | +0.096 [+0.049, +0.145] | 0.00884 |

## Difficulty map: slices where the router's own regret is higher than elsewhere (287 tests)

Regret vs the oracle and vs the cheapest satisfactory model, and latency wasted vs that model; slice mean minus the rest, Holm-corrected. Hard slices show up here for every router; compare routers on the paired table above.

| mode | slice | n | metric | inside | outside | diff [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| fast | source=triviaqa_nocontext | 157 | latency_waste_s | 0.888 | -3.170 | +4.058 [+3.454, +4.649] | 4.18e-37 |
| accurate | length_tercile=long | 959 | latency_waste_s | 24.509 | 15.234 | +9.275 [+7.907, +10.770] | 1.19e-35 |
| accurate | use_case=drafting_rewriting | 278 | latency_waste_s | 38.590 | 16.155 | +22.435 [+18.780, +25.886] | 7.64e-32 |
| accurate | source=ifeval | 278 | latency_waste_s | 38.590 | 16.155 | +22.435 [+18.772, +26.096] | 7.64e-32 |
| accurate | source=finqa | 129 | latency_waste_s | 36.530 | 17.464 | +19.066 [+15.643, +22.338] | 8.63e-27 |
| fast | chosen_arm=qwen3-0.6b | 1797 | regret_oracle | 0.402 | 0.222 | +0.180 [+0.150, +0.214] | 2.08e-25 |
| fast | source=squad_v2 | 158 | latency_waste_s | 0.623 | -3.156 | +3.779 [+3.110, +4.451] | 8.49e-25 |
| fast | chosen_arm=qwen3-0.6b | 1797 | regret_target | 0.397 | 0.222 | +0.176 [+0.142, +0.211] | 4.59e-24 |
| fast | length_tercile=short | 968 | latency_waste_s | 1.311 | -5.099 | +6.410 [+5.149, +7.626] | 1.05e-22 |
| accurate | density_tercile=mid | 962 | latency_waste_s | 23.399 | 15.775 | +7.624 [+6.026, +9.298] | 6.88e-18 |
| balanced | source=banking77 | 183 | latency_waste_s | 10.398 | 2.321 | +8.077 [+6.346, +9.818] | 2.4e-17 |
| accurate | source=liquid_structured_extraction | 130 | latency_waste_s | 31.157 | 17.711 | +13.447 [+10.291, +16.586] | 2.49e-15 |
| fast | use_case=general_knowledge | 514 | latency_waste_s | 1.922 | -4.004 | +5.926 [+4.329, +7.409] | 2.57e-13 |
| fast | density_tercile=dense | 962 | regret_target | 0.428 | 0.283 | +0.146 [+0.107, +0.181] | 3.31e-13 |
| balanced | chosen_arm=qwen3-0.6b | 475 | regret_oracle | 0.352 | 0.190 | +0.162 [+0.122, +0.206] | 3.84e-13 |
| fast | source=squad_v1 | 79 | latency_waste_s | 0.164 | -3.037 | +3.201 [+2.390, +3.995] | 5.58e-13 |
| fast | density_tercile=dense | 962 | regret_oracle | 0.429 | 0.287 | +0.142 [+0.110, +0.178] | 1.36e-12 |
| fast | source=finqa | 129 | regret_target | 0.643 | 0.316 | +0.327 [+0.244, +0.405] | 3.63e-12 |
| fast | source=finqa | 129 | regret_oracle | 0.643 | 0.320 | +0.324 [+0.235, +0.405] | 6.49e-12 |
| fast | use_case=analyst | 536 | regret_target | 0.470 | 0.299 | +0.171 [+0.125, +0.214] | 2.79e-11 |
| balanced | chosen_arm=qwen3-0.6b | 475 | regret_target | 0.338 | 0.189 | +0.149 [+0.107, +0.189] | 6.12e-11 |
| fast | use_case=analyst | 536 | regret_oracle | 0.470 | 0.303 | +0.167 [+0.122, +0.214] | 9.4e-11 |
| balanced | use_case=general_knowledge | 514 | latency_waste_s | 6.704 | 1.995 | +4.710 [+3.326, +6.150] | 1.02e-09 |
| fast | source=banking77 | 183 | regret_target | 0.563 | 0.315 | +0.247 [+0.172, +0.323] | 5.15e-09 |
| fast | source=banking77 | 183 | regret_oracle | 0.563 | 0.319 | +0.244 [+0.169, +0.316] | 9.48e-09 |
| balanced | source=squad_v2 | 158 | latency_waste_s | 5.150 | 2.699 | +2.451 [+1.745, +3.234] | 2.24e-08 |
| balanced | length_tercile=short | 968 | latency_waste_s | 5.496 | 1.490 | +4.006 [+2.764, +5.359] | 3.31e-08 |
| accurate | source=hotpotqa_distractor | 154 | latency_waste_s | 25.847 | 17.892 | +7.955 [+5.571, +10.532] | 5.65e-08 |
| balanced | source=mmlu | 229 | latency_waste_s | 9.381 | 2.269 | +7.111 [+4.917, +9.335] | 7.23e-08 |
| fast | use_case=triage_extraction | 313 | regret_oracle | 0.475 | 0.317 | +0.158 [+0.107, +0.211] | 1.22e-07 |

Plain-language patterns for these slices: patterns.md (written by an agent from flagged_samples.jsonl).

## Sanity checks

| check | status | value | detail |
|---|---|---|---|
| no train/test id overlap | n/a | null | pass --train-ids to check |
| oracle >= router >= worst arm [fast] | PASS | 0.4519 | oracle 0.7862, worst arm 0.3838 |
| oracle >= router >= worst arm [balanced] | PASS | 0.5695 | oracle 0.7862, worst arm 0.3838 |
| oracle >= router >= worst arm [accurate] | PASS | 0.6539 | oracle 0.7862, worst arm 0.3838 |
| always-arm means reproduce the label files | PASS | 0.0 | 5 arms compared (auto-graded rows) |
| mode ordering: latency non-decreasing | PASS | [7.43, 13.22, 28.7] | fast <= balanced <= accurate |
| mode ordering: quality non-decreasing | PASS | [0.4519, 0.5695, 0.6539] | fast <= balanced <= accurate (0.005 tolerance) |
| choice distribution not degenerate [fast] | PASS | {"qwen3-0.6b": 0.623, "qwen3-1.7b": 0.212, "qwen3-4b": 0.049, "qwen2.5-coder-1.5b": 0.102, "granite-4.2-3b": 0.014} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [balanced] | PASS | {"qwen3-0.6b": 0.165, "qwen3-1.7b": 0.371, "qwen3-4b": 0.231, "qwen2.5-coder-1.5b": 0.144, "granite-4.2-3b": 0.089} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [accurate] | PASS | {"qwen3-0.6b": 0.0, "qwen3-1.7b": 0.0, "qwen3-4b": 0.844, "qwen2.5-coder-1.5b": 0.006, "granite-4.2-3b": 0.151} | max share < 0.95 and >= 2 arms above 5% |
| calibration: expected calibration error < 0.10 | PASS | 0.0201 | slope 1.16; reliability (pred, real, n): (0.18,0.15,158), (0.25,0.19,736), (0.36,0.37,1313), (0.46,0.46,3920), (0.55,0.53,4179), (0.64,0.66,2567), (0.73,0.80,1489), (0.81,0.77,68) |
| relative prediction carries signal (corr of within-question deviations > 0) | PASS | 0.3166 | correlation of pred_q - row mean with true_q - row mean |
| graders give 1.0 to the gold answer | PASS | 0.9996 | 2349 questions with a formattable gold answer |
| CPU decode speed decreases with model size | PASS | {"qwen3-0.6b": 23.72, "qwen2.5-coder-1.5b": 14.1, "qwen3-1.7b": 11.28, "granite-4.2-3b": 6.26, "qwen3-4b": 5.26} | params_b ascending |
| mean realised latency per arm (CPU profile x actual tokens) | INFO | {"qwen3-0.6b": 4.89, "qwen3-1.7b": 12.45, "qwen3-4b": 28.97, "qwen2.5-coder-1.5b": 11.28, "granite-4.2-3b": 35.85} | not required to be monotone: an arm that writes longer answers is slower than a bigger one |
| router overhead | n/a | null | no route_ms in decisions (use --engine) |
| shuffled-label control: fine_resid_knn gain vs topic ~0 | PASS | -0.0001 | CI [-0.0048, +0.0049] with labels shuffled within use case (development CV); real labels +0.0099 |
| best-of-3 judge position bias | n/a | null | no runs/judge_best3 file yet |
