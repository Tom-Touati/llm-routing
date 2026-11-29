# Memorisation of public benchmark questions (gap 8)

Completion probe: each model continues the first half of a question; 'verbatim' = it reproduces 8 words in a row of the true continuation. Agent-written questions were never published, so they are the no-memorisation baseline.

| model | verbatim, public | verbatim, agent-written | overlap (LCS), public | overlap, agent-written | LCS gap 95% CI |
|---|---|---|---|---|---|
| granite-4.2-3b | 6.6% | 2.0% | 0.221 | 0.156 | [+0.032, +0.097] |
| llama-3.2-1b | 6.6% | 0.0% | 0.221 | 0.133 | [+0.054, +0.121] |
| phi-4-mini | 9.3% | 0.0% | 0.244 | 0.149 | [+0.058, +0.130] |
| qwen2.5-coder-1.5b | 6.6% | 0.0% | 0.241 | 0.148 | [+0.056, +0.128] |
| qwen3-0.6b | 7.1% | 0.0% | 0.214 | 0.124 | [+0.062, +0.118] |
| qwen3-1.7b | 6.6% | 0.0% | 0.229 | 0.155 | [+0.041, +0.106] |
| qwen3-4b | 5.8% | 0.0% | 0.232 | 0.166 | [+0.034, +0.098] |

| dataset (all models) | n | verbatim | overlap (LCS) |
|---|---|---|---|
| wikitablequestions | 126 | 36.5% | 0.523 |
| gretel_text_to_sql | 133 | 25.6% | 0.254 |
| mmlu | 112 | 8.0% | 0.279 |
| arc_challenge | 112 | 5.4% | 0.259 |
| finqa | 133 | 5.3% | 0.243 |
| hotpotqa_distractor | 133 | 5.3% | 0.216 |
| gsm8k | 133 | 0.8% | 0.291 |
| agent_written | 357 | 0.3% | 0.147 |
| banking77 | 7 | 0.0% | 0.164 |
| bfcl_v3_ast | 49 | 0.0% | 0.216 |
| ifeval | 126 | 0.0% | 0.120 |
| liquid_structured_extraction | 133 | 0.0% | 0.099 |
| mbpp | 77 | 0.0% | 0.120 |
| squad_v1 | 133 | 0.0% | 0.167 |
| squad_v2 | 126 | 0.0% | 0.156 |
| xlam_function_calling | 49 | 0.0% | 0.227 |
