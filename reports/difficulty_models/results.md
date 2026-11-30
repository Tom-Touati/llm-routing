# Difficulty models from Hugging Face, judged on our models' real results

Correlation: the model's score (oriented so larger = harder) vs the share of our five models that answered right; a perfect difficulty measure is strongly negative. AUROC: does it tell when Qwen3-0.6B is right (0.5 = no). Path AUC: the item-response difficulty head on the model's outputs plus our embedding, used as the quality predictor (the shipped router family: fresh test 0.6107, never-used datasets 0.7450).

| model | field | corr waves 1-2 | corr fresh | corr never-used | AUROC 0.6B right (fresh) | path AUC fresh | path AUC never-used |
|---|---|---|---|---|---|---|---|
| (ours) embedding difficulty head | difficulty | -0.43 | -0.45 | -0.23 | 0.687 | 0.6054 | 0.7667 |
| (ours) qwen3-0.6b confidence | mean_logprob | -0.19 | -0.27 | -0.25 | 0.670 | 0.6055 | 0.7660 |
| Horizon-Labs__multilingual-prompt-task-complexity-small | contextual_knowledge | -0.16 | -0.21 | -0.32 | 0.563 | 0.6057 | 0.7670 |
| Tamarillo__prompt-complexity-router-tiny-en | p_weak_ok | -0.11 | -0.18 | -0.03 | 0.581 | 0.6054 | 0.7666 |
| Tamarillo__prompt-complexity-router-small | p_weak_ok | -0.10 | -0.17 | +0.03 | 0.574 | 0.6055 | 0.7666 |
| Tamarillo__prompt-complexity-router-base | p_weak_ok | -0.10 | -0.16 | -0.11 | 0.569 | 0.6053 | 0.7666 |
| nvidia-prompt-complexity | reasoning | -0.15 | -0.16 | -0.15 | 0.557 | 0.6049 | 0.7662 |
| Gramli__complexity-scorer | complexity | -0.11 | -0.06 | -0.26 | 0.510 | 0.6051 | 0.7673 |
| BCN001__llm-complexity-router | p_complex | -0.07 | -0.06 | -0.12 | 0.485 | 0.6055 | 0.7666 |
| convaiinnovations__laya | p_hard | -0.07 | -0.03 | +0.12 | 0.537 | 0.6053 | 0.7662 |
| ilya-kolchinsky__PromptComplexityEstimator | complexity | -0.07 | -0.03 | +0.23 | 0.534 | 0.6054 | 0.7666 |
| TextCortex__raya | p_frontier | -0.04 | -0.03 | -0.01 | 0.489 | 0.6055 | 0.7666 |
| scombat__s1d1-router | needs_tools | -0.03 | -0.03 | -0.02 | 0.531 | 0.6052 | 0.7666 |
| palboy__laya-model-router | p_small | -0.03 | +0.00 | +0.00 | 0.499 | 0.6054 | 0.7664 |

## Within topic (what the router does not already know)

Within-dataset and within-cluster correlation (each topic's average removed from both sides), within-dataset AUROC for when Qwen3-0.6B is right, and the router plus this model's within-cluster difficulty (path AUC gain vs the router alone, paired bootstrap; * p < 0.05, ** p < 0.01).

| model | wcorr dataset (fresh) | wcorr cluster (fresh) | wcorr cluster (never-used) | within AUROC 0.6B (fresh) | router + difficulty, fresh | router + difficulty, never-used |
|---|---|---|---|---|---|---|
| (ours) embedding difficulty head | -0.28 | -0.31 | -0.08 | 0.626 | +0.0007 [-0.0004, +0.0018] | -0.0024 [-0.0087, +0.0009] |
| ilya-kolchinsky__PromptComplexityEstimator | -0.16 | -0.17 | -0.00 | 0.587 | -0.0004 [-0.0022, +0.0014] | -0.0163** [-0.0204, -0.0121] |
| (ours) qwen3-0.6b confidence | -0.11 | -0.14 | -0.21 | 0.661 | +0.0011* [+0.0000, +0.0021] | +0.0006 [-0.0005, +0.0015] |
| Gramli__complexity-scorer | -0.16 | -0.14 | -0.16 | 0.540 | +0.0008 [-0.0002, +0.0019] | +0.0015 [-0.0014, +0.0029] |
| Horizon-Labs__multilingual-prompt-task-complexity-small | -0.10 | -0.09 | -0.12 | 0.517 | +0.0005 [-0.0006, +0.0016] | +0.0004 [-0.0002, +0.0007] |
| palboy__laya-model-router | -0.06 | -0.08 | +0.00 | 0.511 | -0.0005 [-0.0012, +0.0002] | +0.0004 [-0.0007, +0.0014] |
| TextCortex__raya | -0.05 | -0.07 | -0.04 | 0.537 | -0.0004 [-0.0015, +0.0006] | -0.0011 [-0.0037, +0.0000] |
| convaiinnovations__laya | -0.04 | -0.07 | -0.00 | 0.527 | -0.0002 [-0.0010, +0.0007] | -0.0122** [-0.0149, -0.0010] |
| Tamarillo__prompt-complexity-router-tiny-en | +0.02 | -0.01 | +0.02 | 0.469 | +0.0000 [-0.0011, +0.0012] | +0.0003 [-0.0019, +0.0011] |
| nvidia-prompt-complexity | +0.02 | -0.00 | -0.00 | 0.475 | -0.0000 [-0.0007, +0.0007] | -0.0002 [-0.0005, +0.0003] |
| Tamarillo__prompt-complexity-router-small | +0.03 | -0.00 | +0.06 | 0.478 | +0.0002 [-0.0012, +0.0016] | -0.0001 [-0.0060, +0.0007] |
| Tamarillo__prompt-complexity-router-base | +0.04 | +0.00 | +0.01 | 0.497 | +0.0002 [-0.0011, +0.0013] | +0.0002 [-0.0037, +0.0010] |
| scombat__s1d1-router | -0.03 | +0.04 | -0.02 | 0.525 | -0.0001 [-0.0009, +0.0006] | -0.0010** [-0.0020, -0.0004] |
| BCN001__llm-complexity-router | +0.05 | +0.05 | -0.03 | 0.454 | -0.0005 [-0.0019, +0.0009] | +0.0012** [+0.0004, +0.0024] |

Probe values (each model's own field and scale):

| model | probe:0 | probe:1 | probe:2 | probe:3 | probe:4 | probe:5 | probe:6 | probe:7 | probe:8 |
|---|---|---|---|---|---|---|---|---|---|
| (ours) embedding difficulty head |  |  |  |  |  |  |  |  |  |
| (ours) qwen3-0.6b confidence |  |  |  |  |  |  |  |  |  |
| Horizon-Labs__multilingual-prompt-task-complexity-small | 0.0612 | 0.0998 | 0.144 | 0.0786 | 0.401 | 0.294 | 0.158 | 0.167 | 0.0479 |
| Tamarillo__prompt-complexity-router-tiny-en | 0.228 | 0.0639 | 0.204 | 0.0939 | 0.0561 | 0.89 | 0.781 | 0.0859 | 0.159 |
| Tamarillo__prompt-complexity-router-small | 0.264 | 0.0976 | 0.201 | 0.0737 | 0.0416 | 0.833 | 0.788 | 0.124 | 0.128 |
| Tamarillo__prompt-complexity-router-base | 0.381 | 0.118 | 0.265 | 0.0864 | 0.04 | 0.876 | 0.782 | 0.11 | 0.119 |
| nvidia-prompt-complexity | 0.0226 | 0.0134 | 0.0155 | 0.0111 | 0.0956 | 0.0352 | 0.0062 |  |  |
| Gramli__complexity-scorer | 0.25 | 0.25 | 0.25 | 0.5 | 0.75 | 0.25 | 0.25 | 0.5 | 0.25 |
| BCN001__llm-complexity-router | 0.00259 | 0.00298 | 0.00256 | 0.00298 | 0.423 | 0.00264 | 0.00253 | 0.985 | 0.00256 |
| convaiinnovations__laya | 0.0471 | 0.0667 | 0.277 | 0.155 | 0.172 | 0.0231 | 0.0915 | 0.33 | 0.0246 |
| ilya-kolchinsky__PromptComplexityEstimator | 0.195 | 0.209 | 0.147 | 0.378 | 0.504 | 0.0554 | 0.38 | 0.434 | 0.529 |
| TextCortex__raya | 0.0054 | 0.0094 | 0.0062 | 0.0965 | 0.0472 | 0.0066 | 0.0009 | 0.247 | 0.004 |
| scombat__s1d1-router | 0.00048 | 3e-05 | 1e-05 | 2e-05 | 0.00011 | 4e-05 | 4e-05 | 2e-05 | 0.00021 |
| palboy__laya-model-router | 0.0001 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
