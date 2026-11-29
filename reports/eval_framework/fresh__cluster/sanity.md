# Sanity checks: fresh__cluster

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
