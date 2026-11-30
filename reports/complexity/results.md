# NVIDIA prompt-complexity classifier as a difficulty signal

Correlation with the share of our five models that answered right (negative = higher score, fewer solve):

| data | creativity_scope | reasoning | contextual_knowledge | number_of_few_shots | domain_knowledge | constraint_ct | prompt_complexity_score | task_type_prob |
|---|---|---|---|---|---|---|---|---|
| waves 1-2 | +0.04 | +0.15 | -0.07 | -0.02 | +0.00 | +0.03 | +0.11 | -0.12 |
| fresh test | +0.02 | +0.13 | -0.07 | +0.01 | +0.06 | +0.02 | +0.12 | -0.15 |
| never-used datasets | +0.01 | +0.14 | -0.29 | +0.02 | +0.17 | -0.02 | +0.16 | -0.05 |

Difficulty head (item-response) on each feature set:

| features | data | corr(difficulty, share solved) | path AUC: head | path AUC: router |
|---|---|---|---|---|
| embedding | fresh test | -0.29 | 0.6055 | 0.6095 |
| embedding | never-used datasets | -0.23 | 0.7667 | 0.7406 |
| nv | fresh test | -0.26 | 0.6061 | 0.6095 |
| nv | never-used datasets | -0.25 | 0.7651 | 0.7406 |
| both | fresh test | -0.31 | 0.6048 | 0.6095 |
| both | never-used datasets | -0.23 | 0.7658 | 0.7406 |

Economy mode on the fresh test (margin from the 95%-of-balanced requirement on validation):

| features | margin | economy quality / s | balanced quality / s | Δ quality 95% CI | Δ seconds 95% CI |
|---|---|---|---|---|---|
| embedding | 0.1 | 0.608 / 26.1 | 0.551 / 10.5 | [+0.035, +0.080] | [+14.7, +16.7] |
| nv | 0.1 | 0.624 / 28.4 | 0.551 / 10.5 | [+0.051, +0.097] | [+16.9, +18.9] |
| both | 0.1 | 0.609 / 26.3 | 0.551 / 10.5 | [+0.037, +0.082] | [+14.9, +16.8] |

Probes (classifier outputs):

| probe | task | complexity | reasoning | constraints |
|---|---|---|---|---|
| probe:0 | Code Generation | 0.188 | 0.023 | 0.177 |
| probe:1 | Code Generation | 0.180 | 0.013 | 0.049 |
| probe:2 | Open QA | 0.155 | 0.015 | 0.036 |
| probe:3 | Code Generation | 0.177 | 0.011 | 0.086 |
| probe:4 | Code Generation | 0.251 | 0.096 | 0.432 |
| probe:5 | Open QA | 0.116 | 0.035 | 0.028 |
| probe:6 | Open QA | 0.061 | 0.006 | 0.009 |
