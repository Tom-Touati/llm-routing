# Hallucination: rates by model and a hallucination-aware router (fresh test)

Label and method: see the docstring of scripts/hallucination.py. A hallucination here is an answer that invents something the task can check: an answer to an unanswerable question, a fact absent from the passage, a confident wrong trivia answer, a function, argument or value that was not offered, a table or column that does not exist, an API that does not exist, an intent not in the list, an extracted value not in the document.

Check against the 20B judge's requirement-level flags: 494 answers, agreement 82%, kappa 0.28 (automatic rate 14%, judge 16%).

Fresh test: 1584 questions, 63% of them checkable for hallucination.

## Hallucination rate by model (checkable answers)

| qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen2.5-coder-1.5b | granite-4.2-3b |
|---|---|---|---|---|
| 23.3% | 23.1% | 16.6% | 23.1% | 16.4% |

| dataset | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen2.5-coder-1.5b | granite-4.2-3b |
|---|---|---|---|---|---|
| banking77 | 12% | 33% | 8% | 29% | 2% |
| bfcl_v3_ast | 17% | 15% | 11% | 17% | 7% |
| gretel_text_to_sql | 6% | 4% | 0% | 4% | 1% |
| hotpotqa_distractor | 10% | 7% | 5% | 9% | 6% |
| liquid_structured_extraction | 10% | 27% | 20% | 27% | 18% |
| mbpp | 19% | 0% | 0% | 0% | 0% |
| squad_v1 | 8% | 8% | 3% | 3% | 0% |
| squad_v2 | 24% | 48% | 24% | 52% | 20% |
| triviaqa_nocontext | 88% | 82% | 72% | 81% | 72% |
| xlam_function_calling | 8% | 8% | 6% | 7% | 8% |

## Routing with a hallucination penalty, at the latency of each mode

Change vs the same router without the penalty, at matched latency (95% CI). Hallucination rate on checkable questions.

| router | fast (6 s): quality, halluc. rate | balanced (11 s): quality, halluc. rate | accurate (25 s): quality, halluc. rate |
|---|---|---|---|
| no penalty | 0.479 (+0.000), 21.2% (+0.0% [+0.0%, +0.0%]) | 0.559 (+0.000), 19.5% (+0.0% [+0.0%, +0.0%]) | 0.658 (+0.000), 16.2% (+0.0% [+0.0%, +0.0%]) |
| per-question, mu=0.25 | 0.483 (+0.004), 20.6% (-0.5% [-1.0%, -0.1%]) | 0.556 (-0.003), 19.1% (-0.4% [-0.8%, +0.1%]) | 0.657 (-0.000), 16.2% (+0.0% [-0.3%, +0.3%]) |
| model average, mu=0.25 | 0.480 (+0.001), 20.8% (-0.4% [-0.7%, -0.1%]) | 0.556 (-0.003), 19.0% (-0.5% [-0.9%, -0.2%]) | 0.657 (-0.000), 16.1% (-0.1% [-0.4%, +0.2%]) |
| per-question, mu=0.5 | 0.483 (+0.004), 20.7% (-0.5% [-0.9%, -0.1%]) | 0.556 (-0.004), 19.4% (-0.1% [-0.7%, +0.4%]) | 0.656 (-0.002), 16.2% (+0.0% [-0.5%, +0.5%]) |
| model average, mu=0.5 | 0.480 (+0.001), 20.7% (-0.5% [-0.9%, -0.1%]) | 0.557 (-0.002), 18.8% (-0.7% [-1.2%, -0.3%]) | 0.658 (+0.000), 16.0% (-0.2% [-0.7%, +0.3%]) |
| per-question, mu=1.0 | 0.485 (+0.006), 19.7% (-1.5% [-2.2%, -0.9%]) | 0.555 (-0.004), 19.0% (-0.5% [-1.2%, +0.0%]) | 0.656 (-0.002), 16.2% (+0.0% [-0.5%, +0.5%]) |
| model average, mu=1.0 | 0.485 (+0.006), 20.2% (-1.0% [-1.7%, -0.3%]) | 0.553 (-0.006), 18.8% (-0.7% [-1.3%, -0.2%]) | 0.657 (-0.001), 16.1% (-0.1% [-0.6%, +0.4%]) |
