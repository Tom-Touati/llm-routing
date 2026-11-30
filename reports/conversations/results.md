# Routing on real conversations

Real first messages people typed into chat assistants (OpenAssistant oasst2 and WildChat-1M; data/conversations/, scripts/conversations_round.py). Test half: 590 messages, 590 with every model's reply graded. Quality: a Qwen3-8B judge's grade of the reply without a reference answer (rubric levels in both orders, mean scaled to 0-1). Seconds: the measured prompt and answer tokens of each reply on the reference CPU profile. Paired bootstrap over messages stratified by source and length; * p < 0.05, ** p < 0.01.

Judge consistency (two rubric orders): exact agreement 77%, within one point 99% (n = 2,950 replies).

## Each model

| model | quality | seconds | answer tokens |
|---|---|---|---|
| qwen3-0.6b | 0.610 | 5.6 | 112 |
| qwen3-1.7b | 0.677 | 20.0 | 201 |
| qwen3-4b | 0.859 | 26.1 | 109 |
| qwen2.5-coder-1.5b | 0.596 | 15.6 | 194 |
| granite-4.2-3b | 0.854 | 34.6 | 187 |

## Policies

| policy | quality | seconds | to 4B | vs shipped balanced: quality | seconds | vs always 4B: quality | seconds | mix (0.6B / 1.7B / 4B / coder / granite) |
|---|---|---|---|---|---|---|---|---|
| always qwen3-0.6b | 0.610 | 5.6 | 0% | -0.188** [-0.214, -0.159] | -15.6** | -0.249** [-0.274, -0.223] | -20.5** | 100% / 0% / 0% / 0% / 0% |
| always qwen3-1.7b | 0.677 | 20.0 | 0% | -0.120** [-0.144, -0.094] | -1.1 | -0.181** [-0.208, -0.156] | -6.1** | 0% / 100% / 0% / 0% / 0% |
| always qwen3-4b | 0.859 | 26.1 | 100% | +0.061** [+0.042, +0.080] | +5.0** |  |  | 0% / 0% / 100% / 0% / 0% |
| always qwen2.5-coder-1.5b | 0.596 | 15.6 | 0% | -0.202** [-0.228, -0.174] | -5.5** | -0.263** [-0.292, -0.233] | -10.5** | 0% / 0% / 0% / 100% / 0% |
| always granite-4.2-3b | 0.854 | 34.6 | 0% | +0.057** [+0.032, +0.081] | +13.5** | -0.004 [-0.027, +0.018] | +8.5** | 0% / 0% / 0% / 0% / 100% |
| shipped fast | 0.687 | 17.4 | 7% | -0.111** [-0.135, -0.089] | -3.7** | -0.172** [-0.198, -0.148] | -8.7** | 15% / 60% / 7% / 17% / 0% |
| shipped balanced | 0.798 | 21.1 | 58% |  |  | -0.061** [-0.080, -0.042] | -5.0** | 8% / 22% / 58% / 12% / 0% |
| balanced, 0.03 per doubling | 0.842 | 25.3 | 86% | +0.044** [+0.028, +0.060] | +4.1** | -0.017** [-0.029, -0.006] | -0.8** | 4% / 0% / 86% / 9% / 0% |
| balanced, 0.05 per doubling | 0.840 | 25.3 | 86% | +0.042** [+0.027, +0.057] | +4.1** | -0.019** [-0.031, -0.007] | -0.8** | 4% / 0% / 86% / 9% / 0% |
| balanced, 0.07 per doubling | 0.825 | 24.5 | 79% | +0.027** [+0.011, +0.043] | +3.4** | -0.034** [-0.049, -0.020] | -1.6** | 7% / 3% / 79% / 11% / 0% |
| balanced, 0.09 per doubling | 0.751 | 18.2 | 44% | -0.046** [-0.067, -0.026] | -3.0** | -0.107** [-0.129, -0.086] | -7.9** | 35% / 13% / 44% / 7% / 0% |
| balanced, 0.11 per doubling | 0.698 | 14.0 | 28% | -0.100** [-0.124, -0.077] | -7.1** | -0.161** [-0.185, -0.137] | -12.1** | 58% / 9% / 28% / 5% / 0% |
| balanced, 0.13 per doubling | 0.659 | 10.4 | 13% | -0.139** [-0.164, -0.113] | -10.8** | -0.200** [-0.224, -0.174] | -15.7** | 77% / 7% / 13% / 3% / 0% |
| balanced, 0.15 per doubling | 0.633 | 8.3 | 6% | -0.165** [-0.191, -0.138] | -12.8** | -0.226** [-0.251, -0.199] | -17.8** | 86% / 5% / 6% / 2% / 0% |
| balanced, 0.20 per doubling | 0.627 | 7.0 | 5% | -0.170** [-0.197, -0.143] | -14.1** | -0.231** [-0.257, -0.205] | -19.1** | 94% / 1% / 5% / 1% / 0% |

## By message length (quality / seconds / share sent to the 4B)

| policy | very_short (n = 82) | short (n = 174) | medium (n = 185) | long (n = 149) |
|---|---|---|---|---|
| always qwen3-0.6b | 0.70 / 2.5 / 0% | 0.63 / 3.9 / 0% | 0.59 / 5.8 / 0% | 0.56 / 8.9 / 0% |
| always qwen3-1.7b | 0.64 / 11.9 / 0% | 0.67 / 15.1 / 0% | 0.72 / 21.4 / 0% | 0.65 / 28.5 / 0% |
| always qwen3-4b | 0.86 / 12.1 / 100% | 0.88 / 16.5 / 100% | 0.86 / 24.8 / 100% | 0.83 / 46.6 / 100% |
| always qwen2.5-coder-1.5b | 0.70 / 7.4 / 0% | 0.64 / 12.1 / 0% | 0.57 / 17.6 / 0% | 0.53 / 21.8 / 0% |
| always granite-4.2-3b | 0.85 / 13.4 / 0% | 0.87 / 24.7 / 0% | 0.86 / 37.9 / 0% | 0.82 / 53.8 / 0% |
| shipped fast | 0.72 / 7.6 / 2% | 0.70 / 13.5 / 7% | 0.73 / 21.4 / 8% | 0.61 / 22.3 / 9% |
| shipped balanced | 0.78 / 7.4 / 26% | 0.83 / 15.0 / 67% | 0.83 / 24.5 / 72% | 0.74 / 31.6 / 47% |
| balanced, 0.03 per doubling | 0.79 / 8.0 / 33% | 0.85 / 15.7 / 86% | 0.86 / 24.7 / 99% | 0.83 / 46.6 / 100% |
| balanced, 0.05 per doubling | 0.78 / 7.9 / 32% | 0.85 / 15.7 / 86% | 0.86 / 24.7 / 98% | 0.83 / 46.6 / 100% |
| balanced, 0.07 per doubling | 0.79 / 7.6 / 26% | 0.83 / 14.9 / 74% | 0.84 / 24.1 / 92% | 0.82 / 45.7 / 97% |
| balanced, 0.09 per doubling | 0.77 / 6.1 / 16% | 0.73 / 9.1 / 33% | 0.75 / 16.8 / 48% | 0.76 / 37.1 / 67% |
| balanced, 0.11 per doubling | 0.74 / 4.7 / 11% | 0.67 / 6.7 / 16% | 0.69 / 12.3 / 30% | 0.71 / 29.8 / 47% |
| balanced, 0.13 per doubling | 0.73 / 3.1 / 5% | 0.64 / 5.7 / 5% | 0.65 / 8.8 / 11% | 0.66 / 21.7 / 29% |
| balanced, 0.15 per doubling | 0.72 / 2.7 / 2% | 0.64 / 4.8 / 1% | 0.61 / 7.8 / 6% | 0.60 / 16.1 / 15% |
| balanced, 0.20 per doubling | 0.70 / 2.6 / 2% | 0.64 / 4.3 / 1% | 0.61 / 7.1 / 5% | 0.59 / 12.6 / 9% |

Shipped balanced's reasons: best quality-for-time trade-off in balanced mode (149); a very simple request: the cheapest model that answers such requests about as well as the best (52); highest predicted quality (0.63), worth the extra time in balanced mode (41); highest predicted quality (0.66), worth the extra time in balanced mode (34); a message with no task in it: the fastest model replies as well as the largest (26); highest predicted quality (0.69), worth the extra time in balanced mode (20); highest predicted quality (0.61), worth the extra time in balanced mode (20); highest predicted quality (0.65), worth the extra time in balanced mode (19)
