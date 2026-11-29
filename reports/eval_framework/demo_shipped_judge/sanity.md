# Sanity checks: demo_shipped_judge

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
