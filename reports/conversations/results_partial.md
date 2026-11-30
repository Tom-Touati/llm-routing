# Routing on real conversations (PARTIAL: 334 of 590 test messages graded for every model, 09:16 UTC)

Real first messages people typed into chat assistants (OpenAssistant oasst2 and WildChat-1M; data/conversations/, scripts/conversations_round.py). Test half: 590 messages, 334 with every model's reply graded. Quality: a Qwen3-8B judge's grade of the reply without a reference answer (rubric levels in both orders, mean scaled to 0-1). Seconds: the measured prompt and answer tokens of each reply on the reference CPU profile. Paired bootstrap over messages stratified by source and length; * p < 0.05, ** p < 0.01.

Judge consistency (two rubric orders): exact agreement 77%, within one point 99% (n = 1,670 replies).

## Each model

| model | quality | seconds | answer tokens |
|---|---|---|---|
| qwen3-0.6b | 0.625 | 5.2 | 104 |
| qwen3-1.7b | 0.708 | 19.3 | 195 |
| qwen3-4b | 0.872 | 23.2 | 96 |
| qwen2.5-coder-1.5b | 0.606 | 15.3 | 190 |
| granite-4.2-3b | 0.875 | 33.3 | 181 |

## Policies

| policy | quality | seconds | to 4B | vs shipped balanced: quality | seconds | vs always 4B: quality | seconds | mix (0.6B / 1.7B / 4B / coder / granite) |
|---|---|---|---|---|---|---|---|---|
| always qwen3-0.6b | 0.625 | 5.2 | 0% | -0.180** [-0.213, -0.145] | -14.0** | -0.247** [-0.278, -0.214] | -18.0** | 100% / 0% / 0% / 0% / 0% |
| always qwen3-1.7b | 0.708 | 19.3 | 0% | -0.097** [-0.126, -0.066] | +0.2 | -0.164** [-0.199, -0.129] | -3.8** | 0% / 100% / 0% / 0% / 0% |
| always qwen3-4b | 0.872 | 23.2 | 100% | +0.068** [+0.043, +0.093] | +4.0** |  |  | 0% / 0% / 100% / 0% / 0% |
| always qwen2.5-coder-1.5b | 0.606 | 15.3 | 0% | -0.199** [-0.235, -0.164] | -3.9** | -0.266** [-0.304, -0.229] | -7.9** | 0% / 0% / 0% / 100% / 0% |
| always granite-4.2-3b | 0.875 | 33.3 | 0% | +0.070** [+0.037, +0.103] | +14.2** | +0.002 [-0.026, +0.030] | +10.1** | 0% / 0% / 0% / 0% / 100% |
| shipped fast | 0.725 | 16.9 | 7% | -0.080** [-0.108, -0.053] | -2.3** | -0.148** [-0.182, -0.117] | -6.3** | 15% / 59% / 7% / 19% / 0% |
| shipped balanced | 0.805 | 19.1 | 54% |  |  | -0.068** [-0.093, -0.043] | -4.0** | 9% / 23% / 54% / 14% / 0% |
| balanced, 0.03 per doubling | 0.845 | 21.9 | 84% | +0.040** [+0.020, +0.060] | +2.8** | -0.027** [-0.044, -0.013] | -1.2** | 4% / 0% / 84% / 12% / 0% |
| balanced, 0.05 per doubling | 0.845 | 21.9 | 84% | +0.040** [+0.020, +0.060] | +2.8** | -0.027** [-0.044, -0.013] | -1.2** | 4% / 0% / 84% / 12% / 0% |
| balanced, 0.07 per doubling | 0.827 | 21.1 | 77% | +0.023* [+0.003, +0.043] | +2.0** | -0.045** [-0.065, -0.027] | -2.0** | 8% / 2% / 77% / 12% / 0% |
| balanced, 0.09 per doubling | 0.760 | 15.8 | 41% | -0.045** [-0.071, -0.018] | -3.3** | -0.113** [-0.142, -0.083] | -7.3** | 36% / 13% / 41% / 10% / 0% |
| balanced, 0.11 per doubling | 0.711 | 11.8 | 25% | -0.094** [-0.124, -0.062] | -7.3** | -0.162** [-0.192, -0.130] | -11.3** | 60% / 9% / 25% / 6% / 0% |
| balanced, 0.13 per doubling | 0.680 | 9.0 | 12% | -0.125** [-0.156, -0.092] | -10.2** | -0.193** [-0.224, -0.160] | -14.2** | 77% / 7% / 12% / 4% / 0% |
| balanced, 0.15 per doubling | 0.651 | 7.3 | 5% | -0.153** [-0.185, -0.119] | -11.8** | -0.221** [-0.251, -0.188] | -15.8** | 87% / 5% / 5% / 3% / 0% |
| balanced, 0.20 per doubling | 0.641 | 6.5 | 4% | -0.164** [-0.196, -0.129] | -12.7** | -0.232** [-0.263, -0.198] | -16.7** | 95% / 1% / 4% / 1% / 0% |
| new balanced (0.08 per doubling + 0.02/s beyond 15 s) | 0.786 | 17.2 | 52% | -0.018 [-0.039, +0.003] | -1.9** | -0.086** [-0.113, -0.059] | -5.9** | 20% / 16% / 52% / 12% / 0% |

## By message length (quality / seconds / share sent to the 4B)

| policy | very_short (n = 39) | short (n = 96) | medium (n = 112) | long (n = 87) |
|---|---|---|---|---|
| always qwen3-0.6b | 0.67 / 2.2 / 0% | 0.67 / 3.7 / 0% | 0.62 / 5.5 / 0% | 0.56 / 7.7 / 0% |
| always qwen3-1.7b | 0.69 / 10.5 / 0% | 0.69 / 14.6 / 0% | 0.76 / 21.3 / 0% | 0.66 / 26.0 / 0% |
| always qwen3-4b | 0.87 / 13.4 / 100% | 0.89 / 14.5 / 100% | 0.89 / 23.5 / 100% | 0.83 / 36.7 / 100% |
| always qwen2.5-coder-1.5b | 0.72 / 4.5 / 0% | 0.67 / 12.1 / 0% | 0.56 / 17.9 / 0% | 0.55 / 20.1 / 0% |
| always granite-4.2-3b | 0.86 / 13.4 / 0% | 0.89 / 23.2 / 0% | 0.90 / 38.4 / 0% | 0.83 / 46.8 / 0% |
| shipped fast | 0.75 / 4.0 / 0% | 0.74 / 12.8 / 7% | 0.77 / 22.0 / 8% | 0.64 / 20.5 / 7% |
| shipped balanced | 0.75 / 4.4 / 8% | 0.80 / 12.8 / 61% | 0.87 / 23.1 / 71% | 0.74 / 27.7 / 45% |
| balanced, 0.03 per doubling | 0.74 / 4.6 / 10% | 0.85 / 13.8 / 80% | 0.89 / 23.5 / 100% | 0.83 / 36.7 / 100% |
| balanced, 0.05 per doubling | 0.74 / 4.6 / 10% | 0.85 / 13.8 / 80% | 0.89 / 23.5 / 99% | 0.83 / 36.7 / 100% |
| balanced, 0.07 per doubling | 0.74 / 4.5 / 10% | 0.83 / 12.7 / 69% | 0.86 / 22.7 / 92% | 0.83 / 35.8 / 97% |
| balanced, 0.09 per doubling | 0.75 / 4.2 / 5% | 0.76 / 8.5 / 32% | 0.77 / 16.3 / 46% | 0.75 / 28.5 / 61% |
| balanced, 0.11 per doubling | 0.72 / 3.8 / 5% | 0.70 / 6.1 / 18% | 0.72 / 12.8 / 29% | 0.70 / 20.4 / 37% |
| balanced, 0.13 per doubling | 0.69 / 2.7 / 3% | 0.69 / 5.0 / 7% | 0.68 / 8.7 / 10% | 0.67 / 16.6 / 23% |
| balanced, 0.15 per doubling | 0.70 / 2.3 / 0% | 0.68 / 3.9 / 2% | 0.65 / 7.8 / 4% | 0.61 / 12.8 / 10% |
| balanced, 0.20 per doubling | 0.67 / 2.2 / 0% | 0.67 / 3.9 / 2% | 0.64 / 7.0 / 4% | 0.59 / 10.5 / 7% |
| new balanced (0.08 per doubling + 0.02/s beyond 15 s) | 0.75 / 4.4 / 8% | 0.80 / 11.1 / 52% | 0.82 / 19.8 / 66% | 0.74 / 26.5 / 53% |

Shipped balanced's reasons: best quality-for-time trade-off in balanced mode (87); a very simple request: the cheapest model that answers such requests about as well as the best (37); highest predicted quality (0.63), worth the extra time in balanced mode (22); highest predicted quality (0.66), worth the extra time in balanced mode (18); a message with no task in it: the fastest model replies as well as the largest (15); highest predicted quality (0.65), worth the extra time in balanced mode (11); highest predicted quality (0.69), worth the extra time in balanced mode (11); highest predicted quality (0.61), worth the extra time in balanced mode (11)
