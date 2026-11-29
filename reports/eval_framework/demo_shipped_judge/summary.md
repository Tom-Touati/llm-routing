# Evaluation framework: demo_shipped_judge

**Evidence: shipped demo router through RouterEngine.route on a stratified fresh-test sample, near-duplicates of its training dropped (descriptive, after the pre-registered test); quality = judge.**

102 questions, 5 models, quality = agent judge; source: reports/eval_framework/demo/decisions_shipped.jsonl

## Routing ratios (src/llm_router/eval/ratios.py; ratios of sums, 95% bootstrap CI stratified by use case)

- R1 `quality_vs_heavy`: routed quality / always-heaviest quality (> 1 beats the heaviest model)
- R2 `quality_vs_target`: routed quality / quality of the cheapest satisfactory model per question
- R3 `latency_vs_target`: routed latency / latency of that cheapest satisfactory model (1 = no wasted time)

| policy | R1 quality vs heaviest | quality vs best single | R2 quality vs target | R3 latency vs target | latency vs heaviest | routed = target |
|---|---|---|---|---|---|---|
| fast | 0.587 [0.493, 0.680] | 0.587 [0.493, 0.680] | 0.515 [0.428, 0.594] | 0.460 [0.359, 0.610] | 0.216 [0.185, 0.252] | 0.25 |
| balanced | 0.713 [0.624, 0.799] | 0.713 [0.624, 0.799] | 0.626 [0.543, 0.703] | 0.857 [0.672, 1.123] | 0.403 [0.350, 0.461] | 0.13 |
| accurate | 0.986 [0.947, 1.025] | 0.986 [0.947, 1.025] | 0.865 [0.795, 0.924] | 2.081 [1.726, 2.600] | 0.978 [0.966, 0.988] | 0.11 |
| always_qwen3-0.6b | 0.559 [0.457, 0.659] | 0.559 [0.457, 0.659] | 0.491 [0.404, 0.566] | 0.324 [0.263, 0.402] | 0.152 [0.136, 0.167] | 0.44 |
| always_qwen3-1.7b | 0.783 [0.709, 0.874] | 0.783 [0.709, 0.874] | 0.687 [0.615, 0.766] | 0.846 [0.707, 1.058] | 0.398 [0.368, 0.427] | 0.15 |
| always_qwen3-4b | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.877 [0.815, 0.935] | 2.128 [1.768, 2.574] | 1.000 [1.000, 1.000] | 0.09 |
| always_qwen2.5-coder-1.5b | 0.629 [0.540, 0.729] | 0.629 [0.540, 0.729] | 0.552 [0.480, 0.634] | 0.748 [0.616, 0.926] | 0.351 [0.312, 0.386] | 0.21 |
| always_granite-4.2-3b | 0.783 [0.679, 0.882] | 0.783 [0.679, 0.882] | 0.687 [0.596, 0.764] | 2.512 [2.106, 3.089] | 1.180 [1.062, 1.326] | 0.12 |

Heaviest arm qwen3-4b, best single arm qwen3-4b; no model satisfactory on 25% of questions; target share: qwen3-0.6b 44%, qwen3-1.7b 15%, qwen3-4b 9%, qwen2.5-coder-1.5b 21%, granite-4.2-3b 12%

## Outcome per question (vs the cheapest satisfactory model)

| mode | on target | overpaid (as good or better, slower) | underpowered (worse than target) |
|---|---|---|---|
| fast | 25% | 24% | 51% |
| balanced | 13% | 45% | 42% |
| accurate | 11% | 74% | 16% |

## Where the router loses to the reference (reports/eval_framework/demo/decisions_basic.jsonl)

Paired per question: reference minus router quality (`quality_loss`), and the same plus the mode's lam x extra seconds (`utility_loss`). Flagged when the slice mean is > 0 at Holm-corrected p < 0.05 (82 tests). `swap` slices are the questions where the two routers chose differently (reference->router).

None flagged.

## Difficulty map: slices where the router's own regret is higher than elsewhere (106 tests)

Regret vs the oracle and vs the cheapest satisfactory model, and latency wasted vs that model; slice mean minus the rest, Holm-corrected. Hard slices show up here for every router; compare routers on the paired table above.

| mode | slice | n | metric | inside | outside | diff [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| fast | use_case=developer | 16 | latency_waste_s | -0.108 | -9.843 | +9.735 [+5.357, +15.029] | 0.00343 |
| fast | length_tercile=mid | 32 | latency_waste_s | 0.040 | -12.136 | +12.176 [+5.730, +19.542] | 0.00581 |
| balanced | density_tercile=sparse | 34 | latency_waste_s | 6.410 | -6.510 | +12.920 [+5.673, +20.956] | 0.0314 |

Plain-language patterns for these slices: patterns.md (written by an agent from flagged_samples.jsonl).

## Sanity checks

| check | status | value | detail |
|---|---|---|---|
| no train/test id overlap | PASS | 0 | 3426 training ids |
| no near-duplicates of training in test (cos >= 0.95) | PASS | 0 | max similarity 0.949, median 0.792 |
| oracle >= router >= worst arm [fast] | PASS | 0.4118 | oracle 0.7990, worst arm 0.3922 |
| oracle >= router >= worst arm [balanced] | PASS | 0.5 | oracle 0.7990, worst arm 0.3922 |
| oracle >= router >= worst arm [accurate] | PASS | 0.6912 | oracle 0.7990, worst arm 0.3922 |
| always-arm means reproduce the label files | PASS | 0.0 | 5 arms compared (auto-graded rows) |
| mode ordering: latency non-decreasing | PASS | [7.09, 13.2, 32.06] | fast <= balanced <= accurate |
| mode ordering: quality non-decreasing | PASS | [0.4118, 0.5, 0.6912] | fast <= balanced <= accurate (0.005 tolerance) |
| choice distribution not degenerate [fast] | PASS | {"qwen3-0.6b": 0.52, "qwen3-1.7b": 0.294, "qwen3-4b": 0.01, "qwen2.5-coder-1.5b": 0.167, "granite-4.2-3b": 0.01} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [balanced] | PASS | {"qwen3-0.6b": 0.137, "qwen3-1.7b": 0.392, "qwen3-4b": 0.245, "qwen2.5-coder-1.5b": 0.167, "granite-4.2-3b": 0.059} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [accurate] | PASS | {"qwen3-0.6b": 0.0, "qwen3-1.7b": 0.0, "qwen3-4b": 0.853, "qwen2.5-coder-1.5b": 0.0, "granite-4.2-3b": 0.147} | max share < 0.95 and >= 2 arms above 5% |
| calibration: expected calibration error < 0.10 | PASS | 0.0481 | slope 0.74; reliability (pred, real, n): (0.27,0.37,27), (0.37,0.32,36), (0.45,0.49,142), (0.55,0.56,154), (0.64,0.51,90), (0.73,0.74,61) |
| relative prediction carries signal (corr of within-question deviations > 0) | PASS | 0.3207 | correlation of pred_q - row mean with true_q - row mean |
| graders give 1.0 to the gold answer | PASS | 1.0 | 88 questions with a formattable gold answer |
| CPU decode speed decreases with model size | PASS | {"qwen3-0.6b": 23.72, "qwen2.5-coder-1.5b": 14.1, "qwen3-1.7b": 11.28, "granite-4.2-3b": 6.26, "qwen3-4b": 5.26} | params_b ascending |
| mean realised latency per arm (CPU profile x actual tokens) | INFO | {"qwen3-0.6b": 5.0, "qwen3-1.7b": 13.04, "qwen3-4b": 32.79, "qwen2.5-coder-1.5b": 11.52, "granite-4.2-3b": 38.71} | not required to be monotone: an arm that writes longer answers is slower than a bigger one |
| router overhead p95 < 150 ms | FAIL | 280.5 | median 38.2 ms over 102 routings; measured on DESKTOP-QL1VDLR (8 logical CPUs, OMP_NUM_THREADS=3) |
| shuffled-label control: fine_resid_knn gain vs topic ~0 | PASS | -0.0001 | CI [-0.0048, +0.0049] with labels shuffled within use case (development CV); real labels +0.0099 |
| best-of-3 judge position bias | n/a | null | no runs/judge_best3 file yet |
