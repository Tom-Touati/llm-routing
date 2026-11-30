# Ablations: every moving part of the shipped system

Trained as the shipped artifact but without the test set (5,405 questions), scored on the second-wave fresh test (1,584 questions never used for training or tuning). Router: cluster[k=32,s=20.0]. Paired stratified bootstrap, B = 1000; differences are variant minus shipped; * p < 0.05, ** p < 0.01.

Path AUC = mean quality over every latency budget between the fastest and the slowest single model (higher is better). Balanced = each variant at the knee of its own validation curve.

| group | variant | moving part | path AUC | vs shipped | balanced quality | vs shipped | balanced seconds | vs shipped |
|---|---|---|---|---|---|---|---|---|
| shipped | **shipped system** | everything below on | 0.6077 |  | 0.542 |  | 10.2 |  |
| ablation | topic table instead of clusters | quality predictor | 0.6048 | -0.0030* [-0.0056, -0.0005] | 0.527 | -0.015** [-0.023, -0.007] | 9.4 | -0.7** [-1.0, -0.5] |
| ablation | 16 clusters instead of 32 | number of clusters | 0.6099 | +0.0022 [-0.0008, +0.0053] | 0.560 | +0.019** [+0.010, +0.027] | 11.1 | +0.9** [+0.8, +1.1] |
| ablation | no shrinkage toward the topic table | shrinkage | 0.6078 | +0.0000 [-0.0006, +0.0007] | 0.544 | +0.003 [-0.001, +0.006] | 10.2 | +0.0 [-0.1, +0.1] |
| ablation | no out-of-distribution guard | guard | 0.6078 | +0.0001 [-0.0005, +0.0008] | 0.561 | +0.020** [+0.012, +0.027] | 11.2 | +1.0** [+0.8, +1.2] |
| ablation | lengths: per-model median (no kNN) | length predictor | 0.6057 | -0.0021* [-0.0042, -0.0001] | 0.540 | -0.002 [-0.012, +0.009] | 9.8 | -0.4* [-0.8, -0.0] |
| ablation | lengths: ridge regression | length predictor | 0.6100 | +0.0023* [+0.0005, +0.0040] | 0.564 | +0.022** [+0.012, +0.033] | 10.8 | +0.6** [+0.3, +0.9] |
| ablation | no hallucination penalty | hallucination penalty | 0.6082 | +0.0004 [-0.0023, +0.0032] | 0.553 | +0.011** [+0.003, +0.019] | 10.5 | +0.3** [+0.1, +0.5] |
| ablation | no unfamiliar-question gate | unfamiliar gate | 0.6071 | -0.0006 [-0.0024, +0.0008] | 0.544 | +0.002 [-0.003, +0.006] | 10.3 | +0.1 [-0.1, +0.2] |
| ablation | gate fallback: topic without difficulty | difficulty measure | 0.6080 | +0.0002 [-0.0001, +0.0005] | 0.542 | +0.001 [-0.001, +0.003] | 10.2 | +0.0 [-0.0, +0.0] |
| ablation | gate: no caution premium (x1.0) | caution premium | 0.6076 | -0.0001 [-0.0013, +0.0010] | 0.528 | -0.013** [-0.020, -0.006] | 9.2 | -1.0** [-1.2, -0.8] |
| ablation | gate: caution premium x1.5 | caution premium | 0.6073 | -0.0005 [-0.0015, +0.0005] | 0.549 | +0.007** [+0.003, +0.011] | 10.5 | +0.3** [+0.2, +0.5] |
| ablation | gate: send flagged questions to Qwen3-4B | gate fallback | 0.6052 | -0.0026* [-0.0053, -0.0001] | 0.552 | +0.010** [+0.005, +0.016] | 11.0 | +0.8** [+0.6, +1.0] |
| ablation | gate flags 20% of familiar questions | gate threshold | 0.6089 | +0.0011 [-0.0005, +0.0032] | 0.538 | -0.003 [-0.008, +0.001] | 10.3 | +0.1 [-0.0, +0.3] |
| ablation | router trained on wave 1 only | training data | 0.6068 | -0.0010 [-0.0031, +0.0012] | 0.553 | +0.011* [+0.001, +0.020] | 10.9 | +0.7** [+0.5, +0.9] |
| baseline | topic routing (basic router) | baseline | 0.6029 | -0.0048 [-0.0101, +0.0002] | 0.548 | +0.007 [-0.007, +0.020] | 11.8 | +1.6** [+1.2, +2.0] |
| baseline | no routing (best single model per budget) | baseline | 0.6043 | -0.0034 [-0.0095, +0.0025] | 0.623 | +0.081** [+0.064, +0.101] | 17.3 | +7.1** [+6.7, +7.6] |
| reference | oracle (hindsight) | ceiling | 0.7779 | +0.1702** [+0.1549, +0.1838] | 0.789 | +0.248** [+0.227, +0.269] | 8.8 | -1.4** [-2.0, -0.7] |

Model usage in balanced mode:

| variant | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen2.5-coder-1.5b | granite-4.2-3b |
|---|---|---|---|---|---|
| shipped system | 24% | 31% | 23% | 16% | 7% |
| topic table instead of clusters | 32% | 24% | 19% | 16% | 8% |
| 16 clusters instead of 32 | 17% | 34% | 26% | 16% | 7% |
| no shrinkage toward the topic table | 24% | 31% | 23% | 16% | 7% |
| no out-of-distribution guard | 19% | 33% | 27% | 14% | 7% |
| lengths: per-model median (no kNN) | 22% | 35% | 21% | 18% | 4% |
| lengths: ridge regression | 17% | 38% | 24% | 14% | 7% |
| no hallucination penalty | 19% | 34% | 23% | 18% | 5% |
| no unfamiliar-question gate | 23% | 32% | 22% | 15% | 7% |
| gate fallback: topic without difficulty | 24% | 31% | 23% | 16% | 7% |
| gate: no caution premium (x1.0) | 24% | 40% | 14% | 16% | 7% |
| gate: caution premium x1.5 | 24% | 29% | 25% | 15% | 7% |
| gate: send flagged questions to Qwen3-4B | 22% | 29% | 27% | 15% | 7% |
| gate flags 20% of familiar questions | 24% | 29% | 25% | 17% | 6% |
| router trained on wave 1 only | 19% | 34% | 24% | 16% | 7% |
| topic routing (basic router) | 18% | 28% | 35% | 18% | 0% |
| no routing (best single model per budget) | 0% | 33% | 66% | 0% | 0% |
| oracle (hindsight) | 57% | 11% | 7% | 19% | 5% |
