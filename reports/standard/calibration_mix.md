# Calibration and traffic mix (development CV, first wave, out-of-fold)

## Calibration of predicted success probabilities (pass/fail prompts)

| router | ECE qwen3-0.6b | ECE qwen3-1.7b | ECE qwen3-4b | ECE qwen2.5-coder-1.5b | ECE granite-4.2-3b | path AUC raw | after isotonic recalibration |
|---|---|---|---|---|---|---|---|
| topic_trained | 0.025 | 0.030 | 0.020 | 0.019 | 0.023 | 0.5936 | 0.5920 |
| fine_topic | 0.036 | 0.051 | 0.049 | 0.035 | 0.036 | 0.5977 | 0.5923 |
| fine_resid_knn | 0.036 | 0.046 | 0.059 | 0.034 | 0.043 | 0.6035 | 0.5963 |

## Gain over topic routing under different traffic mixes (path AUC, 95% CI)

| traffic mix | fine_topic | fine_resid_knn |
|---|---|---|
| as sampled (micro) | +0.0042 [+0.0014, +0.0069] | +0.0099 [+0.0046, +0.0149] |
| uniform over use cases (macro) | +0.0048 [+0.0022, +0.0075] | +0.0126 [+0.0066, +0.0183] |
| developer-heavy | +0.0030 [-0.0002, +0.0063] | +0.0068 [+0.0008, +0.0131] |
| support-heavy | +0.0104 [+0.0053, +0.0153] | +0.0245 [+0.0159, +0.0345] |
| analyst-heavy | +0.0030 [+0.0002, +0.0056] | +0.0093 [+0.0045, +0.0141] |
| agents (tool calling) | +0.0045 [+0.0023, +0.0074] | +0.0106 [+0.0054, +0.0166] |
