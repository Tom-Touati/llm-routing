# Agent judge vs auto-graders (demo evaluation sample)

120 questions judged (120 with judge output); 600 (question, model) pairs have both scores.

- pass/fail agreement (score >= 0.5): 92.8%, Cohen's kappa 0.85
- Spearman correlation of scores: 0.83
- mean score: judge 0.518, auto 0.582
- judge passes what the grader fails: 3.2%; judge fails what the grader passes: 4.0%

| source | pairs | agreement | judge mean | auto mean |
|---|---|---|---|---|
| arc_challenge | 35 | 100% | 0.76 | 0.77 |
| banking77 | 35 | 100% | 0.37 | 0.37 |
| bfcl_v3_ast | 35 | 89% | 0.63 | 0.69 |
| finqa | 35 | 94% | 0.29 | 0.40 |
| gretel_text_to_sql | 45 | 100% | 0.76 | 0.87 |
| gsm8k | 35 | 100% | 0.43 | 0.51 |
| hotpotqa_distractor | 40 | 78% | 0.81 | 0.57 |
| ifeval | 35 | 63% | 0.23 | 0.54 |
| liquid_structured_extraction | 35 | 71% | 0.50 | 0.86 |
| mbpp | 35 | 100% | 0.49 | 0.51 |
| mmlu | 45 | 100% | 0.67 | 0.67 |
| squad_v1 | 35 | 100% | 0.93 | 0.94 |
| squad_v2 | 35 | 100% | 0.49 | 0.50 |
| triviaqa_nocontext | 35 | 100% | 0.11 | 0.11 |
| wikitablequestions | 50 | 96% | 0.18 | 0.24 |
| xlam_function_calling | 35 | 91% | 0.66 | 0.80 |
