# Sanity checks: fresh__topic_trained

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
