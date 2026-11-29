# Evaluation framework: dev_cv__fine_resid_knn

**Evidence: development CV, includes the original test items.**

2886 questions, 5 models, quality = auto-graders; source: reports/eval_framework/decisions/cv5_all__fine_resid_knn.jsonl

## Routing ratios (src/llm_router/eval/ratios.py; ratios of sums, 95% bootstrap CI stratified by use case)

- R1 `quality_vs_heavy`: routed quality / always-heaviest quality (> 1 beats the heaviest model)
- R2 `quality_vs_target`: routed quality / quality of the cheapest satisfactory model per question
- R3 `latency_vs_target`: routed latency / latency of that cheapest satisfactory model (1 = no wasted time)

| policy | R1 quality vs heaviest | quality vs best single | R2 quality vs target | R3 latency vs target | latency vs heaviest | routed = target |
|---|---|---|---|---|---|---|
| fast | 0.690 [0.667, 0.713] | 0.690 [0.667, 0.713] | 0.575 [0.555, 0.594] | 0.716 [0.676, 0.759] | 0.257 [0.245, 0.269] | 0.38 |
| balanced | 0.889 [0.868, 0.911] | 0.889 [0.868, 0.911] | 0.740 [0.723, 0.757] | 1.326 [1.266, 1.388] | 0.475 [0.462, 0.488] | 0.22 |
| accurate | 1.014 [1.003, 1.024] | 1.014 [1.003, 1.024] | 0.844 [0.830, 0.859] | 2.736 [2.627, 2.838] | 0.981 [0.974, 0.987] | 0.08 |
| always_qwen3-0.6b | 0.589 [0.565, 0.606] | 0.589 [0.565, 0.606] | 0.490 [0.470, 0.504] | 0.471 [0.453, 0.488] | 0.169 [0.165, 0.172] | 0.53 |
| always_qwen3-1.7b | 0.845 [0.817, 0.867] | 0.845 [0.817, 0.867] | 0.704 [0.683, 0.721] | 1.199 [1.152, 1.248] | 0.430 [0.423, 0.436] | 0.14 |
| always_qwen3-4b | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.833 [0.819, 0.847] | 2.790 [2.678, 2.902] | 1.000 [1.000, 1.000] | 0.07 |
| always_qwen2.5-coder-1.5b | 0.725 [0.705, 0.748] | 0.725 [0.705, 0.748] | 0.604 [0.588, 0.624] | 1.087 [1.035, 1.130] | 0.389 [0.381, 0.398] | 0.20 |
| always_granite-4.2-3b | 0.908 [0.884, 0.931] | 0.908 [0.884, 0.931] | 0.756 [0.738, 0.774] | 3.453 [3.294, 3.573] | 1.237 [1.215, 1.270] | 0.06 |

Heaviest arm qwen3-4b, best single arm qwen3-4b; no model satisfactory on 22% of questions; target share: qwen3-0.6b 53%, qwen3-1.7b 14%, qwen3-4b 7%, qwen2.5-coder-1.5b 20%, granite-4.2-3b 6%

## Outcome per question (vs the cheapest satisfactory model)

| mode | on target | overpaid (as good or better, slower) | underpowered (worse than target) |
|---|---|---|---|
| fast | 38% | 24% | 37% |
| balanced | 22% | 54% | 24% |
| accurate | 8% | 78% | 14% |

## Where the router loses to the reference (reports/eval_framework/decisions/cv5_all__topic_trained.jsonl)

Paired per question: reference minus router quality (`quality_loss`), and the same plus the mode's lam x extra seconds (`utility_loss`). Flagged when the slice mean is > 0 at Holm-corrected p < 0.05 (246 tests). `swap` slices are the questions where the two routers chose differently (reference->router).

| mode | slice | n | metric | mean loss [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| fast | use_case=developer | 463 | quality_loss | +0.104 [+0.073, +0.134] | 5.61e-09 |
| fast | use_case=developer | 463 | utility_loss | +0.103 [+0.073, +0.135] | 7.92e-09 |
| fast | source=mbpp | 259 | quality_loss | +0.162 [+0.116, +0.209] | 2.16e-08 |
| fast | source=mbpp | 259 | utility_loss | +0.161 [+0.114, +0.215] | 3.04e-08 |
| fast | chosen_arm=qwen3-0.6b | 1800 | quality_loss | +0.040 [+0.026, +0.054] | 4.61e-07 |
| fast | length_tercile=short | 968 | quality_loss | +0.072 [+0.045, +0.097] | 8.08e-07 |
| fast | length_tercile=short | 968 | utility_loss | +0.070 [+0.047, +0.095] | 2.02e-06 |
| fast | chosen_arm=qwen3-0.6b | 1800 | utility_loss | +0.036 [+0.023, +0.050] | 9.18e-06 |
| fast | swap=qwen3-1.7b->qwen3-0.6b | 289 | quality_loss | +0.106 [+0.062, +0.153] | 0.00129 |
| fast | swap=qwen2.5-coder-1.5b->qwen3-0.6b | 332 | quality_loss | +0.123 [+0.066, +0.178] | 0.00262 |
| fast | density_tercile=mid | 962 | quality_loss | +0.048 [+0.025, +0.070] | 0.00395 |
| fast | density_tercile=mid | 962 | utility_loss | +0.046 [+0.024, +0.068] | 0.00852 |
| fast | swap=qwen2.5-coder-1.5b->qwen3-0.6b | 332 | utility_loss | +0.115 [+0.055, +0.164] | 0.0103 |
| fast | swap=qwen3-1.7b->qwen3-0.6b | 289 | utility_loss | +0.094 [+0.047, +0.142] | 0.0116 |
| balanced | source=liquid_structured_extraction | 130 | quality_loss | +0.066 [+0.032, +0.103] | 0.0353 |

## Difficulty map: slices where the router's own regret is higher than elsewhere (289 tests)

Regret vs the oracle and vs the cheapest satisfactory model, and latency wasted vs that model; slice mean minus the rest, Holm-corrected. Hard slices show up here for every router; compare routers on the paired table above.

| mode | slice | n | metric | inside | outside | diff [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| fast | source=triviaqa_nocontext | 157 | latency_waste_s | 0.784 | -3.166 | +3.950 [+3.356, +4.533] | 2.94e-35 |
| accurate | length_tercile=long | 959 | latency_waste_s | 24.041 | 15.034 | +9.007 [+7.631, +10.377] | 4.36e-34 |
| accurate | use_case=drafting_rewriting | 278 | latency_waste_s | 38.205 | 15.876 | +22.329 [+18.938, +25.934] | 2.65e-31 |
| accurate | source=ifeval | 278 | latency_waste_s | 38.205 | 15.876 | +22.329 [+18.765, +26.242] | 2.65e-31 |
| accurate | source=finqa | 129 | latency_waste_s | 36.344 | 17.170 | +19.174 [+15.839, +22.538] | 1.83e-26 |
| fast | source=squad_v2 | 158 | latency_waste_s | 0.591 | -3.156 | +3.747 [+3.048, +4.473] | 2.97e-24 |
| fast | chosen_arm=qwen3-0.6b | 1800 | regret_oracle | 0.401 | 0.228 | +0.173 [+0.138, +0.206] | 3.98e-23 |
| fast | length_tercile=short | 968 | latency_waste_s | 1.281 | -5.086 | +6.367 [+5.160, +7.608] | 2.52e-22 |
| fast | chosen_arm=qwen3-0.6b | 1800 | regret_target | 0.396 | 0.228 | +0.169 [+0.134, +0.202] | 7.36e-22 |
| accurate | density_tercile=mid | 962 | latency_waste_s | 22.807 | 15.637 | +7.171 [+5.411, +8.852] | 9.06e-16 |
| accurate | source=hotpotqa_distractor | 154 | latency_waste_s | 28.313 | 17.447 | +10.866 [+8.256, +13.431] | 3.33e-15 |
| balanced | source=banking77 | 183 | latency_waste_s | 9.870 | 2.947 | +6.923 [+5.475, +8.859] | 2.11e-14 |
| fast | use_case=general_knowledge | 514 | latency_waste_s | 2.054 | -4.035 | +6.089 [+4.505, +7.557] | 1e-13 |
| balanced | source=mmlu | 229 | latency_waste_s | 12.392 | 2.610 | +9.783 [+7.100, +12.286] | 3.61e-13 |
| fast | source=squad_v1 | 79 | latency_waste_s | 0.164 | -3.039 | +3.203 [+2.354, +3.975] | 5.65e-13 |
| fast | density_tercile=dense | 962 | regret_target | 0.429 | 0.285 | +0.144 [+0.108, +0.179] | 5.95e-13 |
| balanced | use_case=general_knowledge | 514 | latency_waste_s | 8.114 | 2.361 | +5.753 [+4.394, +7.243] | 6.2e-13 |
| fast | density_tercile=dense | 962 | regret_oracle | 0.430 | 0.289 | +0.141 [+0.106, +0.178] | 2.41e-12 |
| fast | source=finqa | 129 | regret_target | 0.643 | 0.318 | +0.325 [+0.246, +0.412] | 5.13e-12 |
| fast | source=finqa | 129 | regret_oracle | 0.643 | 0.322 | +0.322 [+0.239, +0.403] | 9.25e-12 |
| fast | use_case=analyst | 536 | regret_target | 0.470 | 0.302 | +0.169 [+0.122, +0.213] | 5.8e-11 |
| fast | use_case=analyst | 536 | regret_oracle | 0.470 | 0.306 | +0.165 [+0.120, +0.208] | 1.94e-10 |
| accurate | source=liquid_structured_extraction | 130 | latency_waste_s | 28.300 | 17.542 | +10.758 [+7.692, +13.771] | 4.24e-10 |
| fast | source=banking77 | 183 | regret_target | 0.563 | 0.317 | +0.246 [+0.173, +0.322] | 7.56e-09 |
| fast | source=banking77 | 183 | regret_oracle | 0.563 | 0.321 | +0.242 [+0.169, +0.316] | 1.36e-08 |
| balanced | chosen_arm=qwen3-0.6b | 426 | regret_oracle | 0.324 | 0.186 | +0.138 [+0.096, +0.179] | 1.43e-08 |
| fast | density_tercile=sparse | 962 | latency_waste_s | -0.690 | -4.081 | +3.392 [+2.293, +4.535] | 1.2e-07 |
| fast | use_case=triage_extraction | 313 | regret_oracle | 0.475 | 0.319 | +0.156 [+0.102, +0.209] | 2.01e-07 |
| balanced | chosen_arm=qwen3-0.6b | 426 | regret_target | 0.313 | 0.185 | +0.129 [+0.086, +0.173] | 2.5e-07 |
| balanced | source=hotpotqa_distractor | 154 | regret_target | 0.390 | 0.193 | +0.197 [+0.122, +0.272] | 7.13e-06 |

Plain-language patterns for these slices: patterns.md (written by an agent from flagged_samples.jsonl).

## Sanity checks

| check | status | value | detail |
|---|---|---|---|
| no train/test id overlap | n/a | null | pass --train-ids to check |
| oracle >= router >= worst arm [fast] | PASS | 0.4501 | oracle 0.7862, worst arm 0.3838 |
| oracle >= router >= worst arm [balanced] | PASS | 0.5793 | oracle 0.7862, worst arm 0.3838 |
| oracle >= router >= worst arm [accurate] | PASS | 0.6609 | oracle 0.7862, worst arm 0.3838 |
| always-arm means reproduce the label files | PASS | 0.0 | 5 arms compared (auto-graded rows) |
| mode ordering: latency non-decreasing | PASS | [7.43, 13.77, 28.41] | fast <= balanced <= accurate |
| mode ordering: quality non-decreasing | PASS | [0.4501, 0.5793, 0.6609] | fast <= balanced <= accurate (0.005 tolerance) |
| choice distribution not degenerate [fast] | PASS | {"qwen3-0.6b": 0.624, "qwen3-1.7b": 0.212, "qwen3-4b": 0.046, "qwen2.5-coder-1.5b": 0.105, "granite-4.2-3b": 0.014} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [balanced] | PASS | {"qwen3-0.6b": 0.148, "qwen3-1.7b": 0.372, "qwen3-4b": 0.201, "qwen2.5-coder-1.5b": 0.182, "granite-4.2-3b": 0.097} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [accurate] | PASS | {"qwen3-0.6b": 0.0, "qwen3-1.7b": 0.014, "qwen3-4b": 0.798, "qwen2.5-coder-1.5b": 0.01, "granite-4.2-3b": 0.178} | max share < 0.95 and >= 2 arms above 5% |
| calibration: expected calibration error < 0.10 | PASS | 0.0222 | slope 1.18; reliability (pred, real, n): (0.08,0.50,4), (0.17,0.15,271), (0.25,0.20,718), (0.36,0.33,1426), (0.46,0.44,3538), (0.54,0.54,4063), (0.65,0.67,2357), (0.74,0.81,1701), (0.83,0.85,351), (0.90,1.00,1) |
| relative prediction carries signal (corr of within-question deviations > 0) | PASS | 0.3245 | correlation of pred_q - row mean with true_q - row mean |
| graders give 1.0 to the gold answer | PASS | 0.9996 | 2349 questions with a formattable gold answer |
| CPU decode speed decreases with model size | PASS | {"qwen3-0.6b": 23.72, "qwen2.5-coder-1.5b": 14.1, "qwen3-1.7b": 11.28, "granite-4.2-3b": 6.26, "qwen3-4b": 5.26} | params_b ascending |
| mean realised latency per arm (CPU profile x actual tokens) | INFO | {"qwen3-0.6b": 4.89, "qwen3-1.7b": 12.45, "qwen3-4b": 28.97, "qwen2.5-coder-1.5b": 11.28, "granite-4.2-3b": 35.85} | not required to be monotone: an arm that writes longer answers is slower than a bigger one |
| router overhead | n/a | null | no route_ms in decisions (use --engine) |
| shuffled-label control: fine_resid_knn gain vs topic ~0 | PASS | -0.0001 | CI [-0.0048, +0.0049] with labels shuffled within use case (development CV); real labels +0.0099 |
| best-of-3 judge position bias | n/a | null | no runs/judge_best3 file yet |
