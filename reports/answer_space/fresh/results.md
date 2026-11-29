# Fresh test: answer-space + density router (qa_resid_aw1_dens)

Pre-registered in reports/prereg_answer_space.md. Train 4865 prompts, fresh test 1584.

**Primary (qa_resid_aw1_dens vs topic_trained):** -0.0075 AUC, 95% CI [-0.0143, -0.0008] -> **not confirmed**.

Key secondary vs fine_topic: -0.0097 [-0.0160, -0.0034]; vs fine_resid_knn: -0.0105 [-0.0179, -0.0024]; vs topic routing with the same kNN length model (quality-only gain): -0.0100 [-0.0166, -0.0036].

| family | AUC | gain vs topic_trained | 95% CI |
|---|---|---|---|
| qa_resid_aw1_dens__no_density | 0.6065 | +0.0034 | [-0.0018, +0.0084] |
| fine_resid_knn | 0.6061 | +0.0030 | [-0.0038, +0.0094] |
| fine_topic | 0.6053 | +0.0022 | [-0.0021, +0.0065] |
| qa_resid_aw1_dens__no_answer_space | 0.6034 | +0.0003 | [-0.0054, +0.0059] |
| no_routing | 0.6034 | +0.0003 | [-0.0047, +0.0049] |
| topic_trained | 0.6031 | +0.0000 | [+0.0000, +0.0000] |
| qa_resid_aw1_dens | 0.5956 | -0.0075 | [-0.0143, -0.0008] |
| qa_resid_aw1_dens__no_penalty | 0.5956 | -0.0075 | [-0.0143, -0.0008] |

## Does sparsity call for a stronger model?

* H1 (data): qwen3-4b minus qwen3-0.6b quality gap: sparse 0.237, mid 0.251, dense 0.298; sparse minus dense -0.061 [-0.129, +0.008].
* H2 (router, balanced mode): share sent to the large tier: sparse 80%, dense 84%; difference -0.04 [-0.09, +0.01].
* H3 (model): predicted gap with sparse-like density features 0.279 vs dense-like 0.274; difference +0.004 [+0.002, +0.007].

## Modes (fitted on validation, realised on the fresh test)

| mode | quality | latency (s) | large tier: sparse / mid / dense | config |
|---|---|---|---|---|
| economic | 0.543 | 10.8 | 48% / 16% / 20% | lam=0.02, kappa=0.5, tau=0.506, sparse needs >= 1.5B |
| balanced | 0.637 | 19.5 | 80% / 55% / 84% | lam=0.005, kappa=0.0, tau=0.219, sparse needs >= 3.0B |
| performance | 0.651 | 23.2 | 95% / 74% / 97% | lam=0.002, kappa=0.0, tau=0.324, sparse needs >= 3.0B |
| always_qwen3-0.6b | 0.395 | 4.0 | | |
| always_qwen3-1.7b | 0.548 | 10.3 | | |
| always_qwen3-4b | 0.657 | 25.5 | | |
| always_qwen2.5-coder-1.5b | 0.487 | 10.0 | | |
| always_granite-4.2-3b | 0.582 | 36.5 | | |
