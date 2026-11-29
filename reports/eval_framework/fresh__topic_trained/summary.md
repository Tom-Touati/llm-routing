# Evaluation framework: fresh__topic_trained

**Evidence: fresh test (second wave, near-duplicates of training removed), routers trained as in the pre-registered run; descriptive analysis after the pre-registered result.**

1584 questions, 5 models, quality = auto-graders; source: reports/eval_framework/decisions/fresh__topic_trained.jsonl

## Routing ratios (src/llm_router/eval/ratios.py; ratios of sums, 95% bootstrap CI stratified by use case)

- R1 `quality_vs_heavy`: routed quality / always-heaviest quality (> 1 beats the heaviest model)
- R2 `quality_vs_target`: routed quality / quality of the cheapest satisfactory model per question
- R3 `latency_vs_target`: routed latency / latency of that cheapest satisfactory model (1 = no wasted time)

| policy | R1 quality vs heaviest | quality vs best single | R2 quality vs target | R3 latency vs target | latency vs heaviest | routed = target |
|---|---|---|---|---|---|---|
| fast | 0.714 [0.682, 0.747] | 0.714 [0.682, 0.747] | 0.595 [0.570, 0.620] | 0.736 [0.686, 0.789] | 0.252 [0.242, 0.263] | 0.34 |
| balanced | 0.843 [0.817, 0.868] | 0.843 [0.817, 0.868] | 0.702 [0.678, 0.727] | 1.385 [1.290, 1.490] | 0.475 [0.459, 0.492] | 0.20 |
| accurate | 0.998 [0.988, 1.008] | 0.998 [0.988, 1.008] | 0.832 [0.812, 0.855] | 2.854 [2.690, 3.035] | 0.978 [0.975, 0.980] | 0.08 |
| always_qwen3-0.6b | 0.602 [0.572, 0.634] | 0.602 [0.572, 0.634] | 0.501 [0.476, 0.526] | 0.453 [0.424, 0.478] | 0.155 [0.150, 0.160] | 0.57 |
| always_qwen3-1.7b | 0.834 [0.807, 0.865] | 0.834 [0.807, 0.865] | 0.695 [0.672, 0.721] | 1.178 [1.117, 1.243] | 0.403 [0.396, 0.411] | 0.11 |
| always_qwen3-4b | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.833 [0.815, 0.858] | 2.919 [2.746, 3.087] | 1.000 [1.000, 1.000] | 0.07 |
| always_qwen2.5-coder-1.5b | 0.742 [0.712, 0.776] | 0.742 [0.712, 0.776] | 0.618 [0.592, 0.645] | 1.143 [1.066, 1.212] | 0.391 [0.380, 0.402] | 0.20 |
| always_granite-4.2-3b | 0.886 [0.853, 0.915] | 0.886 [0.853, 0.915] | 0.738 [0.713, 0.764] | 4.186 [3.917, 4.429] | 1.434 [1.391, 1.479] | 0.05 |

Heaviest arm qwen3-4b, best single arm qwen3-4b; no model satisfactory on 21% of questions; target share: qwen3-0.6b 57%, qwen3-1.7b 11%, qwen3-4b 7%, qwen2.5-coder-1.5b 20%, granite-4.2-3b 5%

## Outcome per question (vs the cheapest satisfactory model)

| mode | on target | overpaid (as good or better, slower) | underpowered (worse than target) |
|---|---|---|---|
| fast | 34% | 33% | 33% |
| balanced | 20% | 55% | 25% |
| accurate | 8% | 78% | 14% |

## Where the router loses to the reference (reports/eval_framework/decisions/fresh__topic_trained.jsonl)

Paired per question: reference minus router quality (`quality_loss`), and the same plus the mode's lam x extra seconds (`utility_loss`). Flagged when the slice mean is > 0 at Holm-corrected p < 0.05 (186 tests). `swap` slices are the questions where the two routers chose differently (reference->router).

None flagged.

## Difficulty map: slices where the router's own regret is higher than elsewhere (270 tests)

Regret vs the oracle and vs the cheapest satisfactory model, and latency wasted vs that model; slice mean minus the rest, Holm-corrected. Hard slices show up here for every router; compare routers on the paired table above.

| mode | slice | n | metric | inside | outside | diff [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| accurate | length_tercile=long | 528 | latency_waste_s | 24.822 | 11.858 | +12.964 [+11.295, +14.659] | 1.61e-45 |
| balanced | use_case=general_knowledge | 494 | latency_waste_s | 9.729 | 0.476 | +9.253 [+7.740, +10.785] | 1.34e-28 |
| balanced | length_tercile=short | 534 | latency_waste_s | 8.463 | 0.767 | +7.697 [+6.307, +9.245] | 1.33e-24 |
| fast | length_tercile=short | 534 | latency_waste_s | 1.564 | -4.269 | +5.833 [+4.697, +6.881] | 9.12e-23 |
| balanced | source=gsm8k | 93 | latency_waste_s | 15.075 | 2.631 | +12.444 [+10.310, +14.728] | 9.24e-23 |
| balanced | source=mmlu | 245 | latency_waste_s | 13.154 | 1.569 | +11.585 [+9.085, +14.136] | 8.76e-19 |
| balanced | source=arc_challenge | 98 | latency_waste_s | 13.551 | 2.689 | +10.861 [+7.720, +13.519] | 2.51e-12 |
| accurate | use_case=tool_calling | 342 | latency_waste_s | 21.253 | 14.782 | +6.471 [+4.817, +8.189] | 3.27e-12 |
| fast | source=gsm8k | 93 | latency_waste_s | 4.141 | -2.704 | +6.845 [+4.983, +8.526] | 5.03e-12 |
| fast | source=triviaqa_nocontext | 151 | latency_waste_s | 0.102 | -2.556 | +2.658 [+1.977, +3.385] | 5.19e-12 |
| accurate | source=bfcl_v3_ast | 200 | latency_waste_s | 23.370 | 15.140 | +8.230 [+6.018, +10.514] | 8.44e-11 |
| accurate | density_tercile=mid | 528 | latency_waste_s | 20.727 | 13.905 | +6.821 [+4.960, +8.726] | 2.08e-10 |
| accurate | source=hotpotqa_distractor | 127 | latency_waste_s | 24.630 | 15.443 | +9.187 [+6.428, +11.796] | 6.36e-10 |
| fast | chosen_arm=qwen3-0.6b | 670 | regret_oracle | 0.408 | 0.256 | +0.152 [+0.105, +0.200] | 9.78e-09 |
| fast | chosen_arm=qwen3-0.6b | 670 | regret_target | 0.407 | 0.255 | +0.151 [+0.102, +0.200] | 1.34e-08 |
| fast | use_case=drafting_rewriting | 22 | latency_waste_s | 17.267 | -2.578 | +19.845 [+12.950, +26.494] | 3.37e-07 |
| fast | source=ifeval | 22 | latency_waste_s | 17.267 | -2.578 | +19.845 [+13.600, +26.725] | 3.37e-07 |
| balanced | length_tercile=long | 528 | regret_oracle | 0.323 | 0.192 | +0.131 [+0.082, +0.174] | 1.82e-06 |
| fast | source=squad_v1 | 37 | latency_waste_s | 0.004 | -2.358 | +2.362 [+1.520, +3.189] | 2.35e-06 |
| balanced | length_tercile=long | 528 | regret_target | 0.321 | 0.192 | +0.129 [+0.083, +0.172] | 3.05e-06 |
| fast | length_tercile=long | 528 | regret_oracle | 0.412 | 0.274 | +0.138 [+0.088, +0.188] | 3.28e-06 |
| fast | length_tercile=long | 528 | regret_target | 0.410 | 0.274 | +0.136 [+0.087, +0.186] | 5.32e-06 |
| fast | source=finqa | 55 | regret_target | 0.655 | 0.307 | +0.347 [+0.217, +0.463] | 1.05e-05 |
| fast | source=finqa | 55 | regret_oracle | 0.655 | 0.308 | +0.346 [+0.218, +0.473] | 1.12e-05 |
| balanced | chosen_arm=qwen3-0.6b | 279 | regret_oracle | 0.367 | 0.208 | +0.159 [+0.103, +0.215] | 1.12e-05 |
| balanced | chosen_arm=qwen3-0.6b | 279 | regret_target | 0.366 | 0.207 | +0.159 [+0.098, +0.215] | 1.14e-05 |
| accurate | source=finqa | 55 | latency_waste_s | 33.088 | 15.571 | +17.517 [+10.703, +24.223] | 1.19e-05 |
| fast | use_case=general_knowledge | 494 | latency_waste_s | 0.009 | -3.350 | +3.359 [+1.957, +4.697] | 1.77e-05 |
| balanced | density_tercile=sparse | 528 | latency_waste_s | 5.825 | 2.130 | +3.695 [+2.322, +5.078] | 2.21e-05 |
| balanced | density_tercile=mid | 528 | latency_waste_s | 6.061 | 2.012 | +4.049 [+2.419, +5.689] | 0.000106 |

Plain-language patterns for these slices: patterns.md (written by an agent from flagged_samples.jsonl).

## Sanity checks

| check | status | value | detail |
|---|---|---|---|
| no train/test id overlap | PASS | 0 | 4865 training ids |
| no near-duplicates of training in test (cos >= 0.95) | PASS | 0 | max similarity 0.950, median 0.780 |
| oracle >= router >= worst arm [fast] | PASS | 0.4691 | oracle 0.7892, worst arm 0.3951 |
| oracle >= router >= worst arm [balanced] | PASS | 0.5535 | oracle 0.7892, worst arm 0.3951 |
| oracle >= router >= worst arm [accurate] | PASS | 0.6559 | oracle 0.7892, worst arm 0.3951 |
| always-arm means reproduce the label files | PASS | 0.0 | 5 arms compared (auto-graded rows) |
| mode ordering: latency non-decreasing | PASS | [6.43, 12.09, 24.91] | fast <= balanced <= accurate |
| mode ordering: quality non-decreasing | PASS | [0.4691, 0.5535, 0.6559] | fast <= balanced <= accurate (0.005 tolerance) |
| choice distribution not degenerate [fast] | PASS | {"qwen3-0.6b": 0.423, "qwen3-1.7b": 0.348, "qwen3-4b": 0.0, "qwen2.5-coder-1.5b": 0.229, "granite-4.2-3b": 0.0} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [balanced] | PASS | {"qwen3-0.6b": 0.176, "qwen3-1.7b": 0.265, "qwen3-4b": 0.374, "qwen2.5-coder-1.5b": 0.186, "granite-4.2-3b": 0.0} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [accurate] | PASS | {"qwen3-0.6b": 0.0, "qwen3-1.7b": 0.0, "qwen3-4b": 0.896, "qwen2.5-coder-1.5b": 0.0, "granite-4.2-3b": 0.104} | max share < 0.95 and >= 2 arms above 5% |
| calibration: expected calibration error < 0.10 | PASS | 0.0229 | slope 0.91; reliability (pred, real, n): (0.30,0.49,49), (0.35,0.36,969), (0.45,0.48,2239), (0.55,0.57,3255), (0.66,0.62,945), (0.71,0.72,449), (0.82,0.81,14) |
| relative prediction carries signal (corr of within-question deviations > 0) | PASS | 0.2817 | correlation of pred_q - row mean with true_q - row mean |
| predicted latency calibrated [qwen3-0.6b] | PASS | 1.0 | median realised/predicted; when chosen, per mode: fast 1.07, balanced 1.07 |
| predicted latency calibrated [qwen3-1.7b] | PASS | 1.01 | median realised/predicted; when chosen, per mode: fast 0.93, balanced 1.19 |
| predicted latency calibrated [qwen3-4b] | PASS | 1.01 | median realised/predicted; when chosen, per mode: balanced 1.34, accurate 1.06 |
| predicted latency calibrated [qwen2.5-coder-1.5b] | PASS | 1.02 | median realised/predicted; when chosen, per mode: fast 1.06, balanced 1.07 |
| predicted latency calibrated [granite-4.2-3b] | PASS | 1.09 | median realised/predicted; when chosen, per mode: accurate 0.77 |
| graders give 1.0 to the gold answer | PASS | 1.0 | 1540 questions with a formattable gold answer |
| CPU decode speed decreases with model size | PASS | {"qwen3-0.6b": 23.72, "qwen2.5-coder-1.5b": 14.1, "qwen3-1.7b": 11.28, "granite-4.2-3b": 6.26, "qwen3-4b": 5.26} | params_b ascending |
| mean realised latency per arm (CPU profile x actual tokens) | INFO | {"qwen3-0.6b": 3.96, "qwen3-1.7b": 10.28, "qwen3-4b": 25.48, "qwen2.5-coder-1.5b": 9.97, "granite-4.2-3b": 36.53} | not required to be monotone: an arm that writes longer answers is slower than a bigger one |
| router overhead | n/a | null | no route_ms in decisions (use --engine) |
| shuffled-label control: fine_resid_knn gain vs topic ~0 | PASS | -0.0001 | CI [-0.0048, +0.0049] with labels shuffled within use case (development CV); real labels +0.0099 |
| best-of-3 judge position bias | n/a | null | no runs/judge_best3 file yet |
