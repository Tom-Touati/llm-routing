# Fresh test: answer-space + density router (qa_resid_aw1_dens)

Pre-registered in reports/prereg_answer_space.md. Train 4865 prompts, fresh test 1584.

**Primary (qa_resid_aw1_dens vs topic_trained):** -0.0077 AUC, 95% CI [-0.0146, -0.0009] -> **not confirmed**.

Key secondary vs fine_topic: -0.0099 [-0.0163, -0.0035]; vs fine_resid_knn: -0.0107 [-0.0181, -0.0026]; vs topic routing with the same kNN length model (quality-only gain): -0.0102 [-0.0169, -0.0038].

| family | AUC | gain vs topic_trained | 95% CI |
|---|---|---|---|
| qa_resid_aw1_dens__no_density | 0.6065 | +0.0034 | [-0.0018, +0.0084] |
| fine_resid_knn | 0.6061 | +0.0030 | [-0.0037, +0.0094] |
| fine_topic | 0.6053 | +0.0022 | [-0.0022, +0.0065] |
| no_routing | 0.6034 | +0.0003 | [-0.0047, +0.0049] |
| topic_trained | 0.6031 | +0.0000 | [+0.0000, +0.0000] |
| qa_resid_aw1_dens__no_answer_space | 0.6010 | -0.0021 | [-0.0086, +0.0039] |
| qa_resid_aw1_dens | 0.5954 | -0.0077 | [-0.0146, -0.0009] |
| qa_resid_aw1_dens__no_penalty | 0.5954 | -0.0077 | [-0.0146, -0.0009] |

## Does sparsity call for a stronger model?

* H1 (data): qwen3-4b minus qwen3-0.6b quality gap: sparse 0.237, mid 0.251, dense 0.298; sparse minus dense -0.061 [-0.129, +0.008].
* H2 (router, balanced mode): share sent to the large tier: sparse 80%, dense 89%; difference -0.09 [-0.13, -0.05].
* H3 (model): predicted gap with sparse-like density features 0.290 vs dense-like 0.286; difference +0.004 [+0.001, +0.006].

## Modes (fitted on validation, realised on the fresh test)

| mode | quality | latency (s) | large tier: sparse / mid / dense | config |
|---|---|---|---|---|
| economic | 0.549 | 10.9 | 46% / 15% / 23% | lam=0.02, kappa=0.0, tau=0.506, sparse needs >= 1.5B |
| balanced | 0.639 | 20.0 | 80% / 56% / 89% | lam=0.005, kappa=0.0, tau=0.219, sparse needs >= 3.0B |
| performance | 0.654 | 25.2 | 100% / 97% / 99% | lam=0.0, kappa=0.0, tau=0.911, sparse needs >= 3.0B |
| always_qwen3-0.6b | 0.395 | 4.0 | | |
| always_qwen3-1.7b | 0.548 | 10.3 | | |
| always_qwen3-4b | 0.657 | 25.5 | | |
| always_qwen2.5-coder-1.5b | 0.487 | 10.0 | | |
| always_granite-4.2-3b | 0.582 | 36.5 | | |

## Best-of-3 (local judge qwen3-4b picks among the router's top three)

n=1561: judge pick 0.632, random of the 3 0.588, oracle of the 3 0.748, always qwen3-4b 0.653, performance mode 0.650. Latency 94.4s vs 25.5s for always-4B. Pick minus 4B: [-0.038, -0.005].

## Few-shot retrieval: quality and CPU latency by top-1 similarity

| arm | sim bin | n | quality without | with | lift 95% CI | latency without (s) | with (s) |
|---|---|---|---|---|---|---|---|
| granite-4.2-3b | 0.75-0.80 | 212 | 0.655 | 0.640 | [-0.072, +0.042] | 44.3 | 43.0 |
| granite-4.2-3b | 0.80-0.85 | 131 | 0.632 | 0.602 | [-0.115, +0.053] | 37.2 | 50.6 |
| granite-4.2-3b | 0.85-0.90 | 211 | 0.546 | 0.562 | [-0.039, +0.074] | 36.1 | 59.4 |
| granite-4.2-3b | 0.90-1.01 | 379 | 0.632 | 0.651 | [-0.023, +0.060] | 30.6 | 55.5 |
| llama-3.2-1b | 0.75-0.80 | 212 | 0.360 | 0.376 | [-0.057, +0.087] | 11.2 | 10.9 |
| llama-3.2-1b | 0.80-0.85 | 131 | 0.388 | 0.314 | [-0.159, +0.010] | 10.8 | 14.3 |
| llama-3.2-1b | 0.85-0.90 | 211 | 0.334 | 0.359 | [-0.024, +0.076] | 9.4 | 16.5 |
| llama-3.2-1b | 0.90-1.01 | 379 | 0.442 | 0.453 | [-0.030, +0.053] | 8.3 | 16.4 |
| phi-4-mini | 0.75-0.80 | 212 | 0.711 | 0.601 | [-0.174, -0.047] | 21.7 | 30.1 |
| phi-4-mini | 0.80-0.85 | 131 | 0.563 | 0.516 | [-0.139, +0.038] | 23.0 | 42.7 |
| phi-4-mini | 0.85-0.90 | 211 | 0.567 | 0.498 | [-0.130, -0.009] | 24.1 | 49.6 |
| phi-4-mini | 0.90-1.01 | 379 | 0.632 | 0.614 | [-0.058, +0.018] | 21.8 | 49.7 |
| qwen2.5-coder-1.5b | 0.75-0.80 | 212 | 0.573 | 0.497 | [-0.146, -0.001] | 13.3 | 11.0 |
| qwen2.5-coder-1.5b | 0.80-0.85 | 131 | 0.518 | 0.467 | [-0.130, +0.027] | 11.3 | 18.0 |
| qwen2.5-coder-1.5b | 0.85-0.90 | 211 | 0.487 | 0.473 | [-0.074, +0.043] | 10.2 | 21.5 |
| qwen2.5-coder-1.5b | 0.90-1.01 | 379 | 0.493 | 0.516 | [-0.021, +0.065] | 9.3 | 21.2 |
| qwen3-0.6b | 0.75-0.80 | 212 | 0.467 | 0.403 | [-0.127, +0.004] | 4.6 | 5.9 |
| qwen3-0.6b | 0.80-0.85 | 131 | 0.389 | 0.366 | [-0.107, +0.058] | 5.4 | 8.8 |
| qwen3-0.6b | 0.85-0.90 | 211 | 0.364 | 0.364 | [-0.055, +0.053] | 4.8 | 9.5 |
| qwen3-0.6b | 0.90-1.01 | 379 | 0.399 | 0.401 | [-0.047, +0.048] | 4.2 | 9.2 |
| qwen3-1.7b | 0.75-0.80 | 212 | 0.681 | 0.632 | [-0.114, +0.015] | 13.0 | 14.9 |
| qwen3-1.7b | 0.80-0.85 | 131 | 0.544 | 0.551 | [-0.069, +0.084] | 12.0 | 21.4 |
| qwen3-1.7b | 0.85-0.90 | 211 | 0.544 | 0.571 | [-0.032, +0.087] | 11.8 | 25.8 |
| qwen3-1.7b | 0.90-1.01 | 379 | 0.541 | 0.563 | [-0.020, +0.062] | 10.6 | 24.4 |
| qwen3-4b | 0.75-0.80 | 212 | 0.736 | 0.766 | [-0.009, +0.074] | 31.6 | 38.6 |
| qwen3-4b | 0.80-0.85 | 131 | 0.692 | 0.663 | [-0.091, +0.033] | 29.3 | 52.7 |
| qwen3-4b | 0.85-0.90 | 211 | 0.652 | 0.622 | [-0.087, +0.028] | 27.6 | 63.2 |
| qwen3-4b | 0.90-1.01 | 379 | 0.670 | 0.654 | [-0.054, +0.021] | 26.2 | 61.0 |

Routing + few-shot (same choices; examples used when top-1 similarity >= theta): quality / latency (s)

| theta | economic | balanced | performance | economic (no examples) | balanced (no examples) | performance (no examples) |
|---|---|---|---|---|---|---|
| 0.75 | 0.543 / 16.5 | 0.625 / 33.5 | 0.652 / 40.7 | 0.549 / 10.9 | 0.639 / 20.0 | 0.654 / 25.2 |
| 0.8 | 0.550 / 16.3 | 0.632 / 32.8 | 0.649 / 39.8 | 0.549 / 10.9 | 0.639 / 20.0 | 0.654 / 25.2 |
| 0.85 | 0.547 / 15.6 | 0.635 / 31.3 | 0.651 / 38.0 | 0.549 / 10.9 | 0.639 / 20.0 | 0.654 / 25.2 |
| 0.9 | 0.550 / 14.0 | 0.638 / 27.5 | 0.653 / 33.3 | 0.549 / 10.9 | 0.639 / 20.0 | 0.654 / 25.2 |
