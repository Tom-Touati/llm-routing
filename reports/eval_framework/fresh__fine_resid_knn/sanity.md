# Sanity checks: fresh__fine_resid_knn

| check | status | value | detail |
|---|---|---|---|
| no train/test id overlap | PASS | 0 | 4865 training ids |
| no near-duplicates of training in test (cos >= 0.95) | PASS | 0 | max similarity 0.950, median 0.780 |
| oracle >= router >= worst arm [fast] | PASS | 0.4649 | oracle 0.7892, worst arm 0.3951 |
| oracle >= router >= worst arm [balanced] | PASS | 0.5837 | oracle 0.7892, worst arm 0.3951 |
| oracle >= router >= worst arm [accurate] | PASS | 0.6549 | oracle 0.7892, worst arm 0.3951 |
| always-arm means reproduce the label files | PASS | 0.0 | 5 arms compared (auto-graded rows) |
| mode ordering: latency non-decreasing | PASS | [6.73, 12.7, 24.52] | fast <= balanced <= accurate |
| mode ordering: quality non-decreasing | PASS | [0.4649, 0.5837, 0.6549] | fast <= balanced <= accurate (0.005 tolerance) |
| choice distribution not degenerate [fast] | PASS | {"qwen3-0.6b": 0.523, "qwen3-1.7b": 0.218, "qwen3-4b": 0.073, "qwen2.5-coder-1.5b": 0.16, "granite-4.2-3b": 0.025} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [balanced] | PASS | {"qwen3-0.6b": 0.135, "qwen3-1.7b": 0.29, "qwen3-4b": 0.312, "qwen2.5-coder-1.5b": 0.193, "granite-4.2-3b": 0.069} | max share < 0.95 and >= 2 arms above 5% |
| choice distribution not degenerate [accurate] | PASS | {"qwen3-0.6b": 0.0, "qwen3-1.7b": 0.039, "qwen3-4b": 0.852, "qwen2.5-coder-1.5b": 0.011, "granite-4.2-3b": 0.098} | max share < 0.95 and >= 2 arms above 5% |
| calibration: expected calibration error < 0.10 | PASS | 0.0262 | slope 1.13; reliability (pred, real, n): (0.09,0.11,18), (0.16,0.14,175), (0.26,0.22,369), (0.36,0.32,985), (0.46,0.47,1769), (0.54,0.57,2422), (0.64,0.66,1206), (0.74,0.76,721), (0.84,0.90,249), (0.92,0.83,6) |
| relative prediction carries signal (corr of within-question deviations > 0) | PASS | 0.2926 | correlation of pred_q - row mean with true_q - row mean |
| predicted latency calibrated [qwen3-0.6b] | PASS | 1.02 | median realised/predicted; when chosen, per mode: fast 1.02, balanced 1.04 |
| predicted latency calibrated [qwen3-1.7b] | PASS | 1.02 | median realised/predicted; when chosen, per mode: fast 1.16, balanced 1.06, accurate 1.01 |
| predicted latency calibrated [qwen3-4b] | PASS | 1.01 | median realised/predicted; when chosen, per mode: fast 0.71, balanced 1.19, accurate 1.02 |
| predicted latency calibrated [qwen2.5-coder-1.5b] | PASS | 1.0 | median realised/predicted; when chosen, per mode: fast 0.99, balanced 1.00, accurate 1.07 |
| predicted latency calibrated [granite-4.2-3b] | FAIL | 1.11 | median realised/predicted; when chosen, per mode: fast 5.52, balanced 1.01, accurate 1.00 |
| graders give 1.0 to the gold answer | PASS | 1.0 | 1540 questions with a formattable gold answer |
| CPU decode speed decreases with model size | PASS | {"qwen3-0.6b": 23.72, "qwen2.5-coder-1.5b": 14.1, "qwen3-1.7b": 11.28, "granite-4.2-3b": 6.26, "qwen3-4b": 5.26} | params_b ascending |
| mean realised latency per arm (CPU profile x actual tokens) | INFO | {"qwen3-0.6b": 3.96, "qwen3-1.7b": 10.28, "qwen3-4b": 25.48, "qwen2.5-coder-1.5b": 9.97, "granite-4.2-3b": 36.53} | not required to be monotone: an arm that writes longer answers is slower than a bigger one |
| router overhead | n/a | null | no route_ms in decisions (use --engine) |
| shuffled-label control: fine_resid_knn gain vs topic ~0 | PASS | -0.0001 | CI [-0.0048, +0.0049] with labels shuffled within use case (development CV); real labels +0.0099 |
| best-of-3 judge position bias | n/a | null | no runs/judge_best3 file yet |
