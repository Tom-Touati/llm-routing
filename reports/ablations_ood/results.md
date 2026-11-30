# Ablations: every moving part of the shipped system

Trained as the shipped artifact but without the test set (7,426 questions), scored on the seven never-used datasets (3,355 questions never used for training or tuning). Router: cluster[k=32,s=5.0]. Paired stratified bootstrap, B = 1000; differences are variant minus shipped; * p < 0.05, ** p < 0.01.

Path AUC = mean quality over every latency budget between the fastest and the slowest single model (higher is better). Balanced = each variant at the knee of its own validation curve.

| group | variant | moving part | path AUC | vs shipped | balanced quality | vs shipped | balanced seconds | vs shipped |
|---|---|---|---|---|---|---|---|---|
| shipped | **shipped system** | everything below on | 0.7537 |  | 0.751 |  | 11.3 |  |
| ablation | topic table instead of clusters | quality predictor | 0.7504 | -0.0033** [-0.0059, -0.0016] | 0.730 | -0.020** [-0.028, -0.012] | 8.9 | -2.4** [-2.6, -2.2] |
| ablation | 16 clusters instead of 32 | number of clusters | 0.7535 | -0.0002 [-0.0015, +0.0014] | 0.743 | -0.007* [-0.013, -0.001] | 9.7 | -1.5** [-1.7, -1.4] |
| ablation | no shrinkage toward the topic table | shrinkage | 0.7538 | +0.0001 [-0.0002, +0.0002] | 0.734 | -0.016** [-0.024, -0.009] | 8.9 | -2.3** [-2.5, -2.2] |
| ablation | no out-of-distribution guard | guard | 0.7532 | -0.0005* [-0.0012, -0.0001] | 0.747 | -0.003 [-0.007, +0.000] | 10.8 | -0.5** [-0.6, -0.4] |
| ablation | lengths: per-model median (no kNN) | length predictor | 0.7561 | +0.0023** [+0.0007, +0.0040] | 0.747 | -0.004 [-0.010, +0.004] | 10.2 | -1.1** [-1.3, -0.9] |
| ablation | lengths: ridge regression | length predictor | 0.7544 | +0.0006 [-0.0009, +0.0022] | 0.723 | -0.027** [-0.035, -0.019] | 8.1 | -3.2** [-3.5, -3.0] |
| ablation | no hallucination penalty | hallucination penalty | 0.7552 | +0.0015* [+0.0005, +0.0026] | 0.738 | -0.012** [-0.019, -0.005] | 9.0 | -2.3** [-2.5, -2.1] |
| ablation | no unfamiliar-question gate | unfamiliar gate | 0.7216 | -0.0321** [-0.0383, -0.0242] | 0.739 | -0.012** [-0.019, -0.004] | 15.4 | +4.1** [+3.6, +4.5] |
| ablation | gate fallback: topic without difficulty | difficulty measure | 0.7539 | +0.0002 [-0.0002, +0.0006] | 0.733 | -0.018** [-0.025, -0.010] | 9.0 | -2.3** [-2.5, -2.1] |
| ablation | gate: no caution premium (x1.0) | caution premium | 0.7532 | -0.0005 [-0.0019, +0.0018] | 0.747 | -0.003 [-0.007, +0.001] | 10.8 | -0.5** [-0.5, -0.4] |
| ablation | gate: caution premium x1.5 | caution premium | 0.7519 | -0.0018** [-0.0032, -0.0005] | 0.779 | +0.028** [+0.022, +0.034] | 13.2 | +1.9** [+1.8, +2.0] |
| ablation | gate: send flagged questions to Qwen3-4B | gate fallback | 0.7561 | +0.0024 [-0.0012, +0.0057] | 0.779 | +0.028** [+0.022, +0.034] | 13.2 | +1.9** [+1.8, +2.0] |
| ablation | gate flags 20% of familiar questions | gate threshold | 0.7613 | +0.0076** [+0.0043, +0.0112] | 0.748 | -0.002 [-0.010, +0.006] | 9.5 | -1.8** [-2.0, -1.6] |
| ablation | router trained on wave 1 only | training data | 0.7523 | -0.0015 [-0.0032, +0.0002] | 0.748 | -0.003 [-0.008, +0.002] | 10.9 | -0.4** [-0.6, -0.2] |
| baseline | topic routing (basic router) | baseline | 0.7677 | +0.0139** [+0.0091, +0.0191] | 0.757 | +0.007 [-0.003, +0.016] | 10.8 | -0.5** [-0.8, -0.3] |
| baseline | no routing (best single model per budget) | baseline | 0.7646 | +0.0109** [+0.0059, +0.0163] | 0.772 | +0.021** [+0.013, +0.030] | 13.3 | +2.0** [+1.8, +2.2] |
| reference | oracle (hindsight) | ceiling | 0.9021 | +0.1484** [+0.1389, +0.1577] | 0.906 | +0.156** [+0.145, +0.168] | 4.4 | -6.9** [-7.3, -6.6] |

Model usage in balanced mode:

| variant | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen2.5-coder-1.5b | granite-4.2-3b |
|---|---|---|---|---|---|
| shipped system | 0% | 28% | 57% | 6% | 9% |
| topic table instead of clusters | 2% | 44% | 34% | 8% | 12% |
| 16 clusters instead of 32 | 0% | 39% | 44% | 8% | 9% |
| no shrinkage toward the topic table | 2% | 43% | 38% | 9% | 9% |
| no out-of-distribution guard | 0% | 32% | 53% | 6% | 9% |
| lengths: per-model median (no kNN) | 2% | 29% | 51% | 9% | 8% |
| lengths: ridge regression | 2% | 49% | 32% | 8% | 9% |
| no hallucination penalty | 0% | 45% | 39% | 8% | 8% |
| no unfamiliar-question gate | 0% | 18% | 51% | 4% | 27% |
| gate fallback: topic without difficulty | 1% | 44% | 38% | 8% | 9% |
| gate: no caution premium (x1.0) | 0% | 32% | 53% | 6% | 9% |
| gate: caution premium x1.5 | 0% | 15% | 73% | 4% | 9% |
| gate: send flagged questions to Qwen3-4B | 0% | 15% | 73% | 4% | 9% |
| gate flags 20% of familiar questions | 2% | 38% | 48% | 9% | 4% |
| router trained on wave 1 only | 0% | 30% | 55% | 6% | 9% |
| topic routing (basic router) | 0% | 35% | 61% | 4% | 0% |
| no routing (best single model per budget) | 0% | 18% | 82% | 0% | 0% |
| oracle (hindsight) | 63% | 10% | 5% | 18% | 3% |
