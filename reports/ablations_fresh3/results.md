# Ablations: every moving part of the shipped system

Trained as the shipped artifact but without the test set (16,168 questions), scored on fresh test 3 (5,731 questions never used for training or tuning). Router: cluster[k=64,s=5.0]. Paired stratified bootstrap, B = 1000; differences are variant minus shipped; * p < 0.05, ** p < 0.01.

Path AUC = mean quality over every latency budget between the fastest and the slowest single model (higher is better). Balanced = each variant at the knee of its own validation curve.

| group | variant | moving part | path AUC | vs shipped | balanced quality | vs shipped | balanced seconds | vs shipped |
|---|---|---|---|---|---|---|---|---|
| shipped | **shipped system** | everything below on | 0.6201 |  | 0.570 |  | 10.4 |  |
| ablation | topic table instead of clusters | quality predictor | 0.6166 | -0.0036** [-0.0054, -0.0018] | 0.550 | -0.020** [-0.025, -0.015] | 9.0 | -1.4** [-1.6, -1.3] |
| ablation | 16 clusters instead of 64 | number of clusters | 0.6187 | -0.0015 [-0.0030, -0.0000] | 0.583 | +0.014** [+0.009, +0.019] | 12.2 | +1.8** [+1.7, +1.9] |
| ablation | no shrinkage toward the topic table | shrinkage | 0.6203 | +0.0002* [+0.0000, +0.0004] | 0.570 | +0.001* [+0.000, +0.002] | 10.5 | +0.0 [-0.0, +0.0] |
| ablation | no out-of-distribution guard | guard | 0.6208 | +0.0007** [+0.0002, +0.0012] | 0.569 | -0.001 [-0.003, +0.002] | 10.2 | -0.2** [-0.3, -0.2] |
| ablation | lengths: per-model median (no kNN) | length predictor | 0.6199 | -0.0002 [-0.0014, +0.0009] | 0.566 | -0.003 [-0.009, +0.002] | 10.6 | +0.1 [-0.1, +0.3] |
| ablation | lengths: ridge regression | length predictor | 0.6222 | +0.0021** [+0.0012, +0.0031] | 0.572 | +0.002 [-0.003, +0.007] | 10.1 | -0.3** [-0.5, -0.2] |
| ablation | no hallucination penalty | hallucination penalty | 0.6205 | +0.0004 [-0.0011, +0.0018] | 0.573 | +0.004 [-0.001, +0.008] | 10.7 | +0.2** [+0.1, +0.4] |
| ablation | no unfamiliar-question gate | unfamiliar gate | 0.6201 | -0.0001 [-0.0010, +0.0008] | 0.569 | -0.000 [-0.003, +0.002] | 10.4 | -0.0 [-0.1, +0.0] |
| ablation | gate fallback: topic without difficulty | difficulty measure | 0.6202 | +0.0000 [-0.0001, +0.0002] | 0.569 | -0.000 [-0.001, +0.001] | 10.5 | +0.0* [+0.0, +0.1] |
| ablation | gate: no caution premium (x1.0) | caution premium | 0.6202 | +0.0000 [-0.0006, +0.0006] | 0.566 | -0.004** [-0.006, -0.001] | 9.9 | -0.6** [-0.7, -0.5] |
| ablation | gate: caution premium x1.5 | caution premium | 0.6188 | -0.0013** [-0.0018, -0.0009] | 0.573 | +0.003** [+0.001, +0.005] | 10.9 | +0.4** [+0.3, +0.5] |
| ablation | gate: send flagged questions to Qwen3-4B | gate fallback | 0.6157 | -0.0045** [-0.0058, -0.0033] | 0.573 | +0.004** [+0.002, +0.006] | 11.1 | +0.7** [+0.6, +0.8] |
| ablation | gate flags 20% of familiar questions | gate threshold | 0.6199 | -0.0003 [-0.0016, +0.0009] | 0.571 | +0.001 [-0.001, +0.004] | 10.7 | +0.2** [+0.1, +0.3] |
| ablation | router trained on wave 1 only | training data | 0.6182 | -0.0019* [-0.0037, -0.0003] | 0.584 | +0.015** [+0.009, +0.021] | 11.9 | +1.5** [+1.3, +1.7] |
| ablation | router trained on waves 1-2 | training data | 0.6192 | -0.0009 [-0.0025, +0.0004] | 0.577 | +0.008** [+0.002, +0.013] | 11.2 | +0.7** [+0.6, +0.9] |
| baseline | topic routing (basic router) | baseline | 0.6164 | -0.0038** [-0.0064, -0.0012] | 0.536 | -0.034** [-0.041, -0.026] | 7.6 | -2.9** [-3.1, -2.7] |
| baseline | no routing (best single model per budget) | baseline | 0.6147 | -0.0054** [-0.0083, -0.0025] | 0.648 | +0.079** [+0.070, +0.089] | 19.0 | +8.5** [+8.3, +8.8] |
| reference | oracle (hindsight) | ceiling | 0.7770 | +0.1568** [+0.1498, +0.1636] | 0.787 | +0.217** [+0.207, +0.228] | 8.5 | -1.9** [-2.3, -1.5] |

Model usage in balanced mode:

| variant | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen2.5-coder-1.5b | granite-4.2-3b |
|---|---|---|---|---|---|
| shipped system | 18% | 38% | 26% | 15% | 2% |
| topic table instead of clusters | 28% | 31% | 21% | 16% | 3% |
| 16 clusters instead of 64 | 12% | 39% | 37% | 9% | 3% |
| no shrinkage toward the topic table | 18% | 38% | 26% | 16% | 2% |
| no out-of-distribution guard | 20% | 36% | 25% | 16% | 2% |
| lengths: per-model median (no kNN) | 22% | 28% | 30% | 19% | 1% |
| lengths: ridge regression | 18% | 39% | 25% | 15% | 2% |
| no hallucination penalty | 14% | 37% | 26% | 21% | 2% |
| no unfamiliar-question gate | 18% | 39% | 25% | 15% | 3% |
| gate fallback: topic without difficulty | 18% | 38% | 27% | 15% | 2% |
| gate: no caution premium (x1.0) | 18% | 41% | 23% | 16% | 2% |
| gate: caution premium x1.5 | 18% | 37% | 29% | 15% | 2% |
| gate: send flagged questions to Qwen3-4B | 17% | 36% | 29% | 15% | 2% |
| gate flags 20% of familiar questions | 18% | 35% | 29% | 16% | 1% |
| router trained on wave 1 only | 14% | 33% | 34% | 16% | 2% |
| router trained on waves 1-2 | 17% | 36% | 32% | 13% | 3% |
| topic routing (basic router) | 25% | 42% | 10% | 22% | 0% |
| no routing (best single model per budget) | 0% | 20% | 79% | 0% | 0% |
| oracle (hindsight) | 57% | 13% | 6% | 19% | 5% |
