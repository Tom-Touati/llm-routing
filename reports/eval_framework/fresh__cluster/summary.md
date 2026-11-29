# Evaluation framework: fresh__cluster

**Evidence: fresh test (second wave, near-duplicates of training removed), routers trained as in the pre-registered run; descriptive analysis after the pre-registered result.**

1584 questions, 5 models, quality = auto-graders; source: reports/eval_framework/decisions/fresh__cluster.jsonl

## Routing ratios (src/llm_router/eval/ratios.py; ratios of sums, 95% bootstrap CI stratified by use case)

- R1 `quality_vs_heavy`: routed quality / always-heaviest quality (> 1 beats the heaviest model)
- R2 `quality_vs_target`: routed quality / quality of the cheapest satisfactory model per question
- R3 `latency_vs_target`: routed latency / latency of that cheapest satisfactory model (1 = no wasted time)

| policy | R1 quality vs heaviest | quality vs best single | R2 quality vs target | R3 latency vs target | latency vs heaviest | routed = target |
|---|---|---|---|---|---|---|
| fast | 0.711 [0.680, 0.744] | 0.711 [0.680, 0.744] | 0.593 [0.566, 0.619] | 0.805 [0.735, 0.877] | 0.276 [0.258, 0.293] | 0.37 |
| balanced | 0.872 [0.845, 0.900] | 0.872 [0.845, 0.900] | 0.726 [0.701, 0.750] | 1.323 [1.232, 1.423] | 0.453 [0.437, 0.470] | 0.19 |
| accurate | 1.003 [0.995, 1.011] | 1.003 [0.995, 1.011] | 0.836 [0.815, 0.859] | 2.881 [2.719, 3.060] | 0.987 [0.985, 0.990] | 0.08 |
| always_qwen3-0.6b | 0.602 [0.572, 0.634] | 0.602 [0.572, 0.634] | 0.501 [0.476, 0.526] | 0.453 [0.424, 0.478] | 0.155 [0.150, 0.160] | 0.57 |
| always_qwen3-1.7b | 0.834 [0.807, 0.865] | 0.834 [0.807, 0.865] | 0.695 [0.672, 0.721] | 1.178 [1.117, 1.243] | 0.403 [0.396, 0.411] | 0.11 |
| always_qwen3-4b | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.833 [0.815, 0.858] | 2.919 [2.746, 3.087] | 1.000 [1.000, 1.000] | 0.07 |
| always_qwen2.5-coder-1.5b | 0.742 [0.712, 0.776] | 0.742 [0.712, 0.776] | 0.618 [0.592, 0.645] | 1.143 [1.066, 1.212] | 0.391 [0.380, 0.402] | 0.20 |
| always_granite-4.2-3b | 0.886 [0.853, 0.915] | 0.886 [0.853, 0.915] | 0.738 [0.713, 0.764] | 4.186 [3.917, 4.429] | 1.434 [1.391, 1.479] | 0.05 |

Heaviest arm qwen3-4b, best single arm qwen3-4b; no model satisfactory on 21% of questions; target share: qwen3-0.6b 57%, qwen3-1.7b 11%, qwen3-4b 7%, qwen2.5-coder-1.5b 20%, granite-4.2-3b 5%

## Outcome per question (vs the cheapest satisfactory model)

| mode | on target | overpaid (as good or better, slower) | underpowered (worse than target) |
|---|---|---|---|
| fast | 37% | 30% | 33% |
| balanced | 19% | 58% | 23% |
| accurate | 8% | 79% | 14% |

## Where the router loses to the reference (reports/eval_framework/decisions/fresh__topic_trained.jsonl)

Paired per question: reference minus router quality (`quality_loss`), and the same plus the mode's lam x extra seconds (`utility_loss`). Flagged when the slice mean is > 0 at Holm-corrected p < 0.05 (226 tests). `swap` slices are the questions where the two routers chose differently (reference->router).

| mode | slice | n | metric | mean loss [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| fast | chosen_arm=qwen3-0.6b | 813 | quality_loss | +0.037 [+0.019, +0.055] | 0.00302 |
| fast | chosen_arm=qwen3-0.6b | 813 | utility_loss | +0.035 [+0.019, +0.054] | 0.00719 |
| balanced | swap=qwen3-4b->qwen3-1.7b | 188 | quality_loss | +0.106 [+0.053, +0.165] | 0.0169 |
| fast | swap=qwen3-1.7b->qwen3-0.6b | 115 | quality_loss | +0.167 [+0.083, +0.264] | 0.0233 |

## Difficulty map: slices where the router's own regret is higher than elsewhere (276 tests)

Regret vs the oracle and vs the cheapest satisfactory model, and latency wasted vs that model; slice mean minus the rest, Holm-corrected. Hard slices show up here for every router; compare routers on the paired table above.

| mode | slice | n | metric | inside | outside | diff [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| accurate | length_tercile=long | 528 | latency_waste_s | 25.579 | 11.841 | +13.738 [+11.858, +15.478] | 1.01e-50 |
| fast | length_tercile=short | 534 | latency_waste_s | 3.519 | -4.363 | +7.882 [+6.351, +9.424] | 1.05e-22 |
| accurate | source=hotpotqa_distractor | 127 | latency_waste_s | 27.848 | 15.424 | +12.423 [+9.794, +14.989] | 7.23e-18 |
| fast | use_case=general_knowledge | 494 | latency_waste_s | 3.545 | -4.086 | +7.631 [+5.939, +9.324] | 5.54e-16 |
| balanced | use_case=general_knowledge | 494 | latency_waste_s | 6.732 | 1.047 | +5.685 [+4.304, +7.129] | 3.26e-12 |
| fast | source=triviaqa_nocontext | 151 | latency_waste_s | 1.151 | -2.007 | +3.158 [+2.324, +4.001] | 5.08e-12 |
| accurate | use_case=tool_calling | 342 | latency_waste_s | 21.253 | 15.090 | +6.163 [+4.508, +7.848] | 6.31e-11 |
| accurate | source=bfcl_v3_ast | 200 | latency_waste_s | 23.370 | 15.416 | +7.954 [+5.692, +10.488] | 5.34e-10 |
| accurate | density_tercile=mid | 528 | latency_waste_s | 20.727 | 14.267 | +6.459 [+4.643, +8.459] | 3.51e-09 |
| fast | chosen_arm=qwen3-0.6b | 813 | regret_oracle | 0.395 | 0.244 | +0.151 [+0.108, +0.199] | 3.82e-09 |
| fast | chosen_arm=qwen3-0.6b | 813 | regret_target | 0.394 | 0.244 | +0.150 [+0.109, +0.194] | 4.84e-09 |
| fast | source=squad_v1 | 37 | latency_waste_s | 0.983 | -1.770 | +2.753 [+1.918, +3.513] | 1.84e-08 |
| fast | density_tercile=sparse | 528 | latency_waste_s | 1.488 | -3.303 | +4.790 [+3.216, +6.386] | 1.59e-07 |
| balanced | source=mmlu | 245 | latency_waste_s | 8.732 | 1.738 | +6.995 [+4.747, +9.405] | 1.91e-07 |
| balanced | length_tercile=short | 534 | latency_waste_s | 5.368 | 1.523 | +3.845 [+2.454, +5.084] | 8.4e-07 |
| balanced | chosen_arm=qwen3-0.6b | 195 | regret_oracle | 0.394 | 0.192 | +0.202 [+0.133, +0.268] | 8.88e-07 |
| balanced | chosen_arm=qwen3-0.6b | 195 | regret_target | 0.389 | 0.192 | +0.197 [+0.126, +0.264] | 2.09e-06 |
| balanced | source=banking77 | 51 | latency_waste_s | 8.313 | 2.637 | +5.676 [+3.619, +7.663] | 4.01e-06 |
| fast | source=squad_v2 | 46 | latency_waste_s | 0.915 | -1.784 | +2.700 [+1.696, +3.640] | 6.12e-06 |
| balanced | source=arc_challenge | 98 | latency_waste_s | 9.476 | 2.381 | +7.095 [+4.305, +9.642] | 1.27e-05 |
| fast | source=finqa | 55 | regret_target | 0.655 | 0.309 | +0.345 [+0.220, +0.474] | 1.33e-05 |
| fast | source=finqa | 55 | regret_oracle | 0.655 | 0.310 | +0.345 [+0.211, +0.470] | 1.43e-05 |
| accurate | source=finqa | 55 | latency_waste_s | 33.088 | 15.821 | +17.267 [+10.812, +23.597] | 1.97e-05 |
| fast | source=mmlu | 245 | latency_waste_s | 4.939 | -2.922 | +7.861 [+4.734, +11.032] | 2.52e-05 |
| balanced | source=squad_v2 | 46 | latency_waste_s | 5.395 | 2.743 | +2.652 [+1.643, +3.645] | 3.34e-05 |
| balanced | source=squad_v1 | 37 | latency_waste_s | 4.826 | 2.772 | +2.054 [+1.225, +2.883] | 5.46e-05 |
| fast | length_tercile=long | 528 | regret_oracle | 0.404 | 0.281 | +0.123 [+0.072, +0.168] | 8.69e-05 |
| fast | length_tercile=long | 528 | regret_target | 0.401 | 0.281 | +0.121 [+0.071, +0.169] | 0.000136 |
| accurate | use_case=drafting_rewriting | 22 | latency_waste_s | 49.259 | 15.958 | +33.301 [+19.019, +47.669] | 0.000179 |
| accurate | source=ifeval | 22 | latency_waste_s | 49.259 | 15.958 | +33.301 [+20.644, +46.834] | 0.000179 |

Plain-language patterns for these slices: patterns.md (written by an agent from flagged_samples.jsonl).

## Sanity checks

| check | status | value | detail |
|---|---|---|---|
| no train/test id overlap | PASS | 0 | 4865 training ids |
| no near-duplicates of training in test (cos >= 0.95) | PASS | 0 | max similarity 0.950, median 0.780 |
| oracle >= router >= worst arm [fast] | PASS | 0.4673 | oracle 0.7892, worst arm 0.3951 |
| oracle >= router >= worst arm [balanced] | PASS | 0.5725 | oracle 0.7892, worst arm 0.3951 |
| oracle >= router >= worst arm [accurate] | PASS | 0.6588 | oracle 0.7892, worst arm 0.3951 |
| always-arm means reproduce the label files | PASS | 0.0 | 5 arms compared (auto-graded rows) |
| mode ordering: latency non-decreasing | PASS | [7.02, 11.55, 25.15] | fast <= balanced <= accurate |
| mode ordering: quality non-decreasing | PASS | [0.4673, 0.5725, 0.6588] | fast <= balanced <= accurate (0.005 tolerance) |
| choice distribution not degenerate [fast] | PASS | {"qwen3-0.6b": 0.513, "qwen3-1.7b": 0.23, "qwen3-4b": 0.081, "qwen2.5-coder-1.5b": 0.15, "granite-4.2-3b": 0.025} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [balanced] | PASS | {"qwen3-0.6b": 0.123, "qwen3-1.7b": 0.353, "qwen3-4b": 0.299, "qwen2.5-coder-1.5b": 0.172, "granite-4.2-3b": 0.052} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [accurate] | PASS | {"qwen3-0.6b": 0.0, "qwen3-1.7b": 0.0, "qwen3-4b": 0.916, "qwen2.5-coder-1.5b": 0.0, "granite-4.2-3b": 0.084} | max share < 0.95 and >= 2 arms above 5% |
| calibration: expected calibration error < 0.10 | PASS | 0.0247 | slope 1.17; reliability (pred, real, n): (0.18,0.19,89), (0.26,0.28,215), (0.35,0.30,646), (0.46,0.48,2242), (0.55,0.54,2774), (0.64,0.66,1366), (0.73,0.81,581), (0.80,0.76,7) |
| relative prediction carries signal (corr of within-question deviations > 0) | PASS | 0.2905 | correlation of pred_q - row mean with true_q - row mean |
| predicted latency calibrated [qwen3-0.6b] | PASS | 1.02 | median realised/predicted; when chosen, per mode: fast 1.02, balanced 1.01 |
| predicted latency calibrated [qwen3-1.7b] | PASS | 1.02 | median realised/predicted; when chosen, per mode: fast 1.10, balanced 1.13 |
| predicted latency calibrated [qwen3-4b] | PASS | 1.01 | median realised/predicted; when chosen, per mode: fast 0.72, balanced 1.02, accurate 1.02 |
| predicted latency calibrated [qwen2.5-coder-1.5b] | PASS | 1.0 | median realised/predicted; when chosen, per mode: fast 0.99, balanced 1.00 |
| predicted latency calibrated [granite-4.2-3b] | FAIL | 1.11 | median realised/predicted; when chosen, per mode: fast 7.78, balanced 0.99, accurate 0.99 |
| graders give 1.0 to the gold answer | PASS | 1.0 | 1540 questions with a formattable gold answer |
| CPU decode speed decreases with model size | PASS | {"qwen3-0.6b": 23.72, "qwen2.5-coder-1.5b": 14.1, "qwen3-1.7b": 11.28, "granite-4.2-3b": 6.26, "qwen3-4b": 5.26} | params_b ascending |
| mean realised latency per arm (CPU profile x actual tokens) | INFO | {"qwen3-0.6b": 3.96, "qwen3-1.7b": 10.28, "qwen3-4b": 25.48, "qwen2.5-coder-1.5b": 9.97, "granite-4.2-3b": 36.53} | not required to be monotone: an arm that writes longer answers is slower than a bigger one |
| router overhead | n/a | null | no route_ms in decisions (use --engine) |
| shuffled-label control: fine_resid_knn gain vs topic ~0 | PASS | -0.0001 | CI [-0.0048, +0.0049] with labels shuffled within use case (development CV); real labels +0.0099 |
| best-of-3 judge position bias | n/a | null | no runs/judge_best3 file yet |
