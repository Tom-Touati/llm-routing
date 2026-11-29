# Evaluation framework: demo_shipped_auto

**Evidence: shipped demo router through RouterEngine.route on a stratified fresh-test sample, near-duplicates of its training dropped (descriptive, after the pre-registered test); quality = auto.**

102 questions, 5 models, quality = auto-graders; source: reports/eval_framework/demo/decisions_shipped.jsonl

## Routing ratios (src/llm_router/eval/ratios.py; ratios of sums, 95% bootstrap CI stratified by use case)

- R1 `quality_vs_heavy`: routed quality / always-heaviest quality (> 1 beats the heaviest model)
- R2 `quality_vs_target`: routed quality / quality of the cheapest satisfactory model per question
- R3 `latency_vs_target`: routed latency / latency of that cheapest satisfactory model (1 = no wasted time)

| policy | R1 quality vs heaviest | quality vs best single | R2 quality vs target | R3 latency vs target | latency vs heaviest | routed = target |
|---|---|---|---|---|---|---|
| fast | 0.727 [0.627, 0.834] | 0.727 [0.627, 0.834] | 0.625 [0.528, 0.717] | 0.588 [0.453, 0.793] | 0.216 [0.185, 0.252] | 0.32 |
| balanced | 0.833 [0.732, 0.930] | 0.833 [0.732, 0.930] | 0.716 [0.620, 0.802] | 1.095 [0.856, 1.488] | 0.403 [0.350, 0.461] | 0.10 |
| accurate | 1.010 [0.990, 1.042] | 1.010 [0.990, 1.042] | 0.869 [0.790, 0.939] | 2.658 [2.119, 3.484] | 0.978 [0.966, 0.988] | 0.05 |
| always_qwen3-0.6b | 0.685 [0.580, 0.800] | 0.685 [0.580, 0.800] | 0.589 [0.492, 0.673] | 0.414 [0.340, 0.530] | 0.152 [0.136, 0.167] | 0.61 |
| always_qwen3-1.7b | 0.889 [0.801, 0.982] | 0.889 [0.801, 0.982] | 0.764 [0.686, 0.846] | 1.081 [0.884, 1.401] | 0.398 [0.368, 0.427] | 0.11 |
| always_qwen3-4b | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.860 [0.783, 0.937] | 2.719 [2.217, 3.473] | 1.000 [1.000, 1.000] | 0.05 |
| always_qwen2.5-coder-1.5b | 0.768 [0.659, 0.887] | 0.768 [0.659, 0.887] | 0.660 [0.575, 0.744] | 0.955 [0.765, 1.239] | 0.351 [0.312, 0.386] | 0.18 |
| always_granite-4.2-3b | 0.860 [0.723, 0.966] | 0.860 [0.723, 0.966] | 0.739 [0.627, 0.819] | 3.209 [2.676, 4.149] | 1.180 [1.062, 1.326] | 0.06 |

Heaviest arm qwen3-4b, best single arm qwen3-4b; no model satisfactory on 18% of questions; target share: qwen3-0.6b 61%, qwen3-1.7b 11%, qwen3-4b 5%, qwen2.5-coder-1.5b 18%, granite-4.2-3b 6%

## Outcome per question (vs the cheapest satisfactory model)

| mode | on target | overpaid (as good or better, slower) | underpowered (worse than target) |
|---|---|---|---|
| fast | 32% | 34% | 33% |
| balanced | 10% | 65% | 25% |
| accurate | 5% | 82% | 13% |

## Where the router loses to the reference (reports/eval_framework/demo/decisions_basic.jsonl)

Paired per question: reference minus router quality (`quality_loss`), and the same plus the mode's lam x extra seconds (`utility_loss`). Flagged when the slice mean is > 0 at Holm-corrected p < 0.05 (82 tests). `swap` slices are the questions where the two routers chose differently (reference->router).

None flagged.

## Difficulty map: slices where the router's own regret is higher than elsewhere (106 tests)

Regret vs the oracle and vs the cheapest satisfactory model, and latency wasted vs that model; slice mean minus the rest, Holm-corrected. Hard slices show up here for every router; compare routers on the paired table above.

None.

Plain-language patterns for these slices: patterns.md (written by an agent from flagged_samples.jsonl).

## Sanity checks

| check | status | value | detail |
|---|---|---|---|
| no train/test id overlap | PASS | 0 | 3426 training ids |
| no near-duplicates of training in test (cos >= 0.95) | PASS | 0 | max similarity 0.949, median 0.792 |
| oracle >= router >= worst arm [fast] | PASS | 0.5138 | oracle 0.8267, worst arm 0.4844 |
| oracle >= router >= worst arm [balanced] | PASS | 0.589 | oracle 0.8267, worst arm 0.4844 |
| oracle >= router >= worst arm [accurate] | PASS | 0.7144 | oracle 0.8267, worst arm 0.4844 |
| always-arm means reproduce the label files | PASS | 0.0 | 5 arms compared (auto-graded rows) |
| mode ordering: latency non-decreasing | PASS | [7.09, 13.2, 32.06] | fast <= balanced <= accurate |
| mode ordering: quality non-decreasing | PASS | [0.5138, 0.589, 0.7144] | fast <= balanced <= accurate (0.005 tolerance) |
| choice distribution not degenerate [fast] | PASS | {"qwen3-0.6b": 0.52, "qwen3-1.7b": 0.294, "qwen3-4b": 0.01, "qwen2.5-coder-1.5b": 0.167, "granite-4.2-3b": 0.01} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [balanced] | PASS | {"qwen3-0.6b": 0.137, "qwen3-1.7b": 0.392, "qwen3-4b": 0.245, "qwen2.5-coder-1.5b": 0.167, "granite-4.2-3b": 0.059} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [accurate] | PASS | {"qwen3-0.6b": 0.0, "qwen3-1.7b": 0.0, "qwen3-4b": 0.853, "qwen2.5-coder-1.5b": 0.0, "granite-4.2-3b": 0.147} | max share < 0.95 and >= 2 arms above 5% |
| calibration: expected calibration error < 0.10 | PASS | 0.0902 | slope 0.66; reliability (pred, real, n): (0.27,0.41,27), (0.37,0.40,36), (0.45,0.58,142), (0.55,0.64,154), (0.64,0.56,90), (0.73,0.76,61) |
| relative prediction carries signal (corr of within-question deviations > 0) | PASS | 0.2558 | correlation of pred_q - row mean with true_q - row mean |
| graders give 1.0 to the gold answer | PASS | 1.0 | 88 questions with a formattable gold answer |
| CPU decode speed decreases with model size | PASS | {"qwen3-0.6b": 23.72, "qwen2.5-coder-1.5b": 14.1, "qwen3-1.7b": 11.28, "granite-4.2-3b": 6.26, "qwen3-4b": 5.26} | params_b ascending |
| mean realised latency per arm (CPU profile x actual tokens) | INFO | {"qwen3-0.6b": 5.0, "qwen3-1.7b": 13.04, "qwen3-4b": 32.79, "qwen2.5-coder-1.5b": 11.52, "granite-4.2-3b": 38.71} | not required to be monotone: an arm that writes longer answers is slower than a bigger one |
| router overhead p95 < 150 ms | FAIL | 280.5 | median 38.2 ms over 102 routings; measured on DESKTOP-QL1VDLR (8 logical CPUs, OMP_NUM_THREADS=3) |
| shuffled-label control: fine_resid_knn gain vs topic ~0 | PASS | -0.0001 | CI [-0.0048, +0.0049] with labels shuffled within use case (development CV); real labels +0.0099 |
| best-of-3 judge position bias | n/a | null | no runs/judge_best3 file yet |
| determinism: same input, same choice | PASS | "40/40" | balanced mode, routed twice |
| router overhead p95 < 150 ms (engine, end to end incl. embedding) | FAIL | 564.2 | median 83.4 ms; measured on DESKTOP-QL1VDLR (8 logical CPUs, OMP_NUM_THREADS=3) |
| paraphrase flip rate < 20% [fast] | PASS | 0.11 | 100 paraphrases of 50 questions; e.g. fresh_agent:developer_6: qwen2.5-coder-1.5b->qwen3-0.6b; fresh_agent:summarization_8: qwen3-0.6b->qwen2.5-coder-1.5b; fresh_agent:analyst_5: qwen3-0.6b->qwen2.5-coder-1.5b |
| paraphrase flip rate < 20% [balanced] | PASS | 0.15 | 100 paraphrases of 50 questions; e.g. fresh_agent:developer_6: qwen2.5-coder-1.5b->qwen3-1.7b; fresh_agent:knowledge_qa_context_6: qwen3-1.7b->qwen3-0.6b; fresh_agent:summarization_8: qwen3-1.7b->qwen3-4b |
| paraphrase flip rate < 20% [accurate] | PASS | 0.0 | 100 paraphrases of 50 questions; e.g.  |
