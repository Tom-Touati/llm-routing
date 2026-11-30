# Balanced: quality guard and unseen datasets, leave one dataset out

Pre-declared in decision.md before running. Leave one dataset out over 20 waves 1-3 datasets (24,879 questions); the router trained on the other datasets each time. Realised quality and reference-CPU seconds; paired differences against (d), bootstrap stratified by dataset (* p < 0.05, ** p < 0.01).

| variant | quality | vs (d) | one-sided 95% bound | mean s | p90 s | 4B / 0.6B |
|---|---|---|---|---|---|---|
| (a) hybrid + guard | 0.5994 | +0.0620** [+0.0579, +0.0663] | +0.0583 | 19.6 | 45.9 | 45% / 0% |
| (b) hybrid + guard, unfamiliar by (c) | 0.6057 | +0.0684** [+0.0645, +0.0724] | +0.0651 | 20.3 | 46.3 | 52% / 0% |
| (c) per-second + guard | 0.6066 | +0.0692** [+0.0653, +0.0731] | +0.0660 | 20.4 | 46.6 | 52% / 0% |
| (d) per-second (reference) | 0.5373 |  |  | 11.5 | 20.7 | 35% / 23% |

Eligible under the rule (not significantly below (d), one-sided bound above -0.005): (a) hybrid + guard, (b) hybrid + guard, unfamiliar by (c), (c) per-second + guard, (d) per-second (reference). **Pick: (d) per-second (reference).**

## Confirmation: never-used datasets (n = 3,335; 44% flagged unfamiliar)

| variant | quality | vs (d) | one-sided 95% bound | mean s | p90 s | 4B / 0.6B |
|---|---|---|---|---|---|---|
| (a) hybrid + guard | 0.7415 | +0.0156** [+0.0060, +0.0258] | +0.0072 | 16.0 | 23.7 | 59% / 0% |
| (b) hybrid + guard, unfamiliar by (c) | 0.7433 | +0.0174** [+0.0075, +0.0273] | +0.0090 | 16.1 | 23.6 | 63% / 0% |
| (c) per-second + guard | 0.7439 | +0.0180** [+0.0084, +0.0273] | +0.0099 | 16.2 | 23.6 | 64% / 0% |
| (d) per-second (reference) | 0.7259 |  |  | 10.3 | 17.6 | 28% / 0% |

## Confirmation: fresh test (n = 1,584; 14% flagged unfamiliar)

| variant | quality | vs (d) | one-sided 95% bound | mean s | p90 s | 4B / 0.6B |
|---|---|---|---|---|---|---|
| (a) hybrid + guard | 0.6151 | +0.0566** [+0.0385, +0.0728] | +0.0429 | 19.1 | 44.1 | 45% / 0% |
| (b) hybrid + guard, unfamiliar by (c) | 0.6164 | +0.0578** [+0.0405, +0.0742] | +0.0437 | 19.1 | 43.9 | 46% / 0% |
| (c) per-second + guard | 0.6203 | +0.0617** [+0.0453, +0.0776] | +0.0477 | 19.2 | 43.9 | 47% / 0% |
| (d) per-second (reference) | 0.5586 |  |  | 10.7 | 21.0 | 24% / 16% |

**Ship: (d) per-second (reference)** (the pick)

## Per held-out dataset (difference against (d))

| dataset | n | flagged | (a) | (b) | (c) |
|---|---|---|---|---|---|
| arc_challenge | 1172 | 55% | +0.016 | +0.016 | +0.017 |
| banking77 | 2100 | 4% | +0.015 | +0.015 | +0.014 |
| bfcl_v3_ast | 2346 | 39% | +0.105 | +0.105 | +0.104 |
| coedit_rewriting | 153 | 65% | +0.006 | +0.008 | +0.020 |
| dialogsum | 180 | 42% | -0.004 | +0.000 | +0.013 |
| finqa | 1108 | 78% | +0.357 | +0.362 | +0.363 |
| gretel_text_to_sql | 2400 | 97% | -0.005 | +0.009 | +0.009 |
| gsm8k | 1319 | 51% | -0.020 | -0.002 | +0.010 |
| hotpotqa_distractor | 1800 | 89% | +0.264 | +0.264 | +0.264 |
| ifeval | 541 | 67% | -0.059 | -0.009 | +0.001 |
| liquid_structured_extraction | 253 | 83% | +0.208 | +0.203 | +0.204 |
| mbpp | 500 | 12% | +0.060 | +0.060 | +0.050 |
| meetingbank | 51 | 100% | +0.146 | +0.124 | +0.124 |
| mmlu | 2700 | 72% | +0.030 | +0.039 | +0.038 |
| samsum | 156 | 30% | +0.088 | +0.083 | +0.079 |
| squad_v1 | 900 | 21% | +0.008 | +0.008 | +0.008 |
| squad_v2 | 1800 | 3% | +0.049 | +0.048 | +0.049 |
| triviaqa_nocontext | 1800 | 85% | -0.011 | +0.003 | +0.005 |
| wikitablequestions | 1800 | 89% | +0.100 | +0.109 | +0.109 |
| xlam_function_calling | 1800 | 35% | +0.002 | +0.006 | +0.007 |
