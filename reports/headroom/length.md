# The latency lever: answer-length prediction

AUC gain over topic routing as shipped (topic quality + mean lengths).

| length model | R2 log tokens (qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen2.5-coder-1.5b, granite-4.2-3b) | topic quality | best router quality |
|---|---|---|---|
| mean | -0.00, -0.01, -0.04, -0.00, -0.07 | +0.0000 | +0.0033 |
| knn | 0.50, 0.47, 0.44, 0.44, 0.31 | +0.0045 | +0.0098 |
| ridge | 0.59, 0.62, 0.63, 0.56, 0.56 | +0.0077 | +0.0116 |
| blend | 0.62, 0.62, 0.62, 0.57, 0.53 | +0.0066 | +0.0110 |
| true lengths |  | +0.0183 | +0.0232 |
