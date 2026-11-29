# Where routing loses, by dataset (fresh test)

Train 4865 questions, test 1584 fresh questions; balanced mode; regret = best possible (quality − 0.0146 × seconds) minus the router's, per question. See the docstring of scripts/domain_errors.py for every column.

| dataset | use case | train n | test n | share of all regret | regret ours / topic | nobody solves | missed, a cheaper model solved | diversity | regret 25% → 100% data | chosen answer unparseable | diagnosis |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mmlu | general_knowledge | 441 | 245 | 23% | 0.382 / 0.412 | 8% | 14% | 0.83 | 0.385 → 0.382 | 2% | routed well |
| gretel_text_to_sql | developer | 396 | 215 | 13% | 0.244 / 0.246 | 20% | 9% | 0.75 | 0.228 → 0.244 | 0% | routed well |
| bfcl_v3_ast | tool_calling | 419 | 200 | 10% | 0.203 / 0.205 | 35% | 6% | 0.75 | 0.210 → 0.203 | 2% | routed well |
| hotpotqa_distractor | knowledge_qa_context | 309 | 127 | 8% | 0.271 / 0.283 | 21% | 4% | 0.82 | 0.292 → 0.271 | 0% | routed well |
| xlam_function_calling | tool_calling | 322 | 142 | 8% | 0.233 / 0.240 | 16% | 13% | 0.54 | 0.231 → 0.233 | 13% | format-limited |
| triviaqa_nocontext | general_knowledge | 312 | 151 | 7% | 0.184 / 0.184 | 56% | 15% | 0.94 | 0.179 → 0.184 | 0% | pool-limited |
| wikitablequestions | analyst | 308 | 69 | 6% | 0.378 / 0.349 | 30% | 17% | 0.95 | 0.377 → 0.378 | 3% | routed well |
| arc_challenge | general_knowledge | 225 | 98 | 6% | 0.242 / 0.277 | 1% | 8% | 0.72 | 0.273 → 0.242 | 0% | routed well |
| gsm8k | analyst | 360 | 93 | 5% | 0.240 / 0.277 | 6% | 5% | 0.64 | 0.253 → 0.240 | 11% | format-limited |
| banking77 | triage_extraction | 364 | 51 | 4% | 0.299 / 0.441 | 37% | 10% | 0.74 | 0.386 → 0.299 | 2% | routed well |
| squad_v2 | knowledge_qa_context | 310 | 46 | 3% | 0.290 / 0.350 | 9% | 20% | 0.70 | 0.319 → 0.290 | 0% | data-limited |
| finqa | analyst | 214 | 55 | 3% | 0.238 / 0.257 | 22% | 5% | 0.86 | 0.264 → 0.238 | 5% | routed well |
| ifeval | drafting_rewriting | 305 | 22 | 2% | 0.452 / 0.641 | 14% | 18% | 0.82 | 0.546 → 0.452 | 23% | format-limited |
| mbpp | developer | 281 | 22 | 1% | 0.209 / 0.206 | 23% | 9% | 0.81 | 0.115 → 0.209 | 0% | routed well |
| squad_v1 | knowledge_qa_context | 158 | 37 | 1% | 0.069 / 0.203 | 3% | 0% | 0.61 | 0.080 → 0.069 | 0% | routed well |
| liquid_structured_extraction | triage_extraction | 141 | 11 | 0% | 0.176 / 0.160 | 0% | 0% | 0.57 | 0.137 → 0.176 | 18% | format-limited |

## Mechanical output errors by model (share of that model's answers on the dataset)

Only failures with a mechanical cause: cut off, empty, repetition, unparseable format, wrong function. Wrong-but-well-formed answers are not counted.

**cut off (token limit)**

| dataset | granite-4.2-3b | llama-3.2-1b | phi-4-mini | qwen2.5-coder-1.5b | qwen3-0.6b | qwen3-1.7b | qwen3-4b |
|---|---|---|---|---|---|---|---|
| arc_challenge | 11% | 0% | 0% | 0% | 0% | 0% | 0% |
| banking77 | 10% | 0% | 0% | 0% | 0% | 0% | 0% |
| bfcl_v3_ast | 4% | 7% | 0% | 0% | 0% | 0% | 0% |
| finqa | 7% | 0% | 0% | 0% | 0% | 0% | 0% |
| gretel_text_to_sql | 7% | 0% | 0% | 0% | 0% | 0% | 0% |
| gsm8k | 13% | 1% | 0% | 0% | 1% | 1% | 1% |
| ifeval | 23% | 18% | 5% | 23% | 5% | 5% | 5% |
| liquid_structured_extraction | 0% | 9% | 0% | 0% | 0% | 0% | 0% |
| mmlu | 25% | 0% | 0% | 4% | 0% | 0% | 0% |
| wikitablequestions | 4% | 0% | 0% | 0% | 10% | 1% | 1% |
| xlam_function_calling | 8% | 4% | 0% | 0% | 0% | 0% | 0% |

**format: invalid JSON**

| dataset | granite-4.2-3b | llama-3.2-1b | phi-4-mini | qwen2.5-coder-1.5b | qwen3-0.6b | qwen3-1.7b | qwen3-4b |
|---|---|---|---|---|---|---|---|
| liquid_structured_extraction | 0% | 0% | 0% | 0% | 9% | 0% | 9% |

**format: no parseable call**

| dataset | granite-4.2-3b | llama-3.2-1b | phi-4-mini | qwen2.5-coder-1.5b | qwen3-0.6b | qwen3-1.7b | qwen3-4b |
|---|---|---|---|---|---|---|---|
| bfcl_v3_ast | 12% | 16% | 18% | 2% | 8% | 1% | 8% |
| xlam_function_calling | 20% | 11% | 13% | 4% | 11% | 13% | 3% |

**repetition loop**

| dataset | granite-4.2-3b | llama-3.2-1b | phi-4-mini | qwen2.5-coder-1.5b | qwen3-0.6b | qwen3-1.7b | qwen3-4b |
|---|---|---|---|---|---|---|---|
| bfcl_v3_ast | 4% | 8% | 0% | 0% | 1% | 0% | 0% |
| finqa | 0% | 7% | 2% | 11% | 11% | 7% | 5% |
| gsm8k | 1% | 2% | 0% | 13% | 17% | 11% | 1% |
| ifeval | 5% | 0% | 9% | 0% | 9% | 5% | 18% |
| liquid_structured_extraction | 18% | 9% | 9% | 0% | 9% | 9% | 9% |
| xlam_function_calling | 4% | 20% | 0% | 0% | 0% | 0% | 0% |

**wrong function chosen**

| dataset | granite-4.2-3b | llama-3.2-1b | phi-4-mini | qwen2.5-coder-1.5b | qwen3-0.6b | qwen3-1.7b | qwen3-4b |
|---|---|---|---|---|---|---|---|
| bfcl_v3_ast | 21% | 26% | 26% | 34% | 36% | 34% | 32% |
| xlam_function_calling | 1% | 2% | 5% | 8% | 10% | 4% | 1% |

