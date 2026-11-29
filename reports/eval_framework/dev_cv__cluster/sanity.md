# Sanity checks: dev_cv__cluster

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
