# Balanced, round 2: with the hallucination penalty, leave one dataset out

Same rule as round 1 (lodo.md, pre-declared in decision.md); variants (e) and (f) added from the decision-algorithm research after round 1 started, so this round is labelled separately. Risk models refitted in every fold. 20 datasets, 24,879 questions; bootstrap by dataset (* p < 0.05, ** p < 0.01).

| variant | quality | vs (d) | one-sided 95% bound | mean s | p90 s | 4B / 0.6B |
|---|---|---|---|---|---|---|
| (a) hybrid + guard, mu 1 | 0.6354 | +0.0829** [+0.0785, +0.0873] | +0.0794 | 24.0 | 50.8 | 69% / 0% |
| (b) hybrid + guard, unfamiliar by (c) | 0.6381 | +0.0856** [+0.0813, +0.0901] | +0.0821 | 24.0 | 50.8 | 72% / 0% |
| (c) per-second + guard, mu 1 | 0.6393 | +0.0869** [+0.0827, +0.0911] | +0.0834 | 24.0 | 50.8 | 70% / 0% |
| (d) per-second 0.0173, mu 1 (reference: the old shipped) | 0.5524 |  |  | 12.6 | 23.2 | 40% / 22% |
| (e) per-second 0.0173, mu 0 | 0.5388 | -0.0137** [-0.0158, -0.0116] | -0.0155 | 11.5 | 20.7 | 34% / 23% |
| (f) per-second 0.0186, mu 0 | 0.5330 | -0.0194** [-0.0220, -0.0168] | -0.0215 | 11.1 | 20.1 | 32% / 24% |

Eligible: (a) hybrid + guard, mu 1, (b) hybrid + guard, unfamiliar by (c), (c) per-second + guard, mu 1, (d) per-second 0.0173, mu 1 (reference: the old shipped). **Pick: (d) per-second 0.0173, mu 1 (reference: the old shipped).**

## Confirmation: never-used datasets (n = 3,335; 44% flagged unfamiliar)

| variant | quality | vs (d) | one-sided 95% bound | mean s | p90 s | 4B / 0.6B |
|---|---|---|---|---|---|---|
| (a) hybrid + guard, mu 1 | 0.7508 | +0.0258** [+0.0171, +0.0342] | +0.0183 | 17.7 | 26.4 | 70% / 0% |
| (b) hybrid + guard, unfamiliar by (c) | 0.7520 | +0.0270** [+0.0183, +0.0354] | +0.0198 | 17.4 | 25.9 | 72% / 0% |
| (c) per-second + guard, mu 1 | 0.7520 | +0.0270** [+0.0183, +0.0354] | +0.0198 | 17.4 | 25.9 | 72% / 0% |
| (d) per-second 0.0173, mu 1 (reference: the old shipped) | 0.7250 |  |  | 12.9 | 20.0 | 37% / 0% |
| (e) per-second 0.0173, mu 0 | 0.7259 | +0.0009 [-0.0051, +0.0075] | -0.0042 | 10.3 | 17.6 | 28% / 0% |
| (f) per-second 0.0186, mu 0 | 0.7244 | -0.0006 [-0.0075, +0.0066] | -0.0060 | 9.7 | 17.5 | 26% / 0% |

## Confirmation: fresh test (n = 1,584; 14% flagged unfamiliar)

| variant | quality | vs (d) | one-sided 95% bound | mean s | p90 s | 4B / 0.6B |
|---|---|---|---|---|---|---|
| (a) hybrid + guard, mu 1 | 0.6293 | +0.0633** [+0.0458, +0.0826] | +0.0490 | 21.3 | 46.4 | 56% / 0% |
| (b) hybrid + guard, unfamiliar by (c) | 0.6319 | +0.0658** [+0.0487, +0.0846] | +0.0516 | 21.2 | 46.4 | 57% / 0% |
| (c) per-second + guard, mu 1 | 0.6345 | +0.0685** [+0.0521, +0.0864] | +0.0545 | 21.1 | 46.2 | 59% / 0% |
| (d) per-second 0.0173, mu 1 (reference: the old shipped) | 0.5660 |  |  | 11.4 | 21.5 | 28% / 16% |
| (e) per-second 0.0173, mu 0 | 0.5586 | -0.0075* [-0.0151, -0.0005] | -0.0138 | 10.7 | 21.0 | 24% / 16% |
| (f) per-second 0.0186, mu 0 | 0.5483 | -0.0177** [-0.0272, -0.0095] | -0.0254 | 10.2 | 20.2 | 23% / 19% |

**Ship: (d) per-second 0.0173, mu 1 (reference: the old shipped)** (the pick)

## Per held-out dataset (difference against (d))

| dataset | n | flagged | a | b | c | e | f |
|---|---|---|---|---|---|---|---|
| arc_challenge | 1172 | 55% | +0.015 | +0.015 | +0.015 | -0.003 | -0.004 |
| banking77 | 2100 | 4% | +0.201 | +0.201 | +0.200 | +0.000 | +0.000 |
| bfcl_v3_ast | 2346 | 39% | +0.103 | +0.103 | +0.102 | -0.002 | -0.006 |
| coedit_rewriting | 153 | 65% | +0.035 | +0.039 | +0.039 | -0.006 | -0.006 |
| dialogsum | 180 | 42% | +0.036 | +0.036 | +0.028 | -0.022 | -0.028 |
| finqa | 1108 | 78% | +0.365 | +0.375 | +0.378 | -0.027 | -0.049 |
| gretel_text_to_sql | 2400 | 97% | +0.008 | +0.010 | +0.010 | -0.004 | -0.007 |
| gsm8k | 1319 | 51% | +0.028 | +0.027 | +0.027 | -0.028 | -0.040 |
| hotpotqa_distractor | 1800 | 89% | +0.260 | +0.260 | +0.260 | -0.004 | -0.004 |
| ifeval | 541 | 67% | +0.005 | +0.006 | +0.005 | -0.012 | -0.012 |
| liquid_structured_extraction | 253 | 83% | +0.212 | +0.214 | +0.211 | -0.014 | -0.025 |
| mbpp | 500 | 12% | +0.096 | +0.096 | +0.096 | -0.022 | -0.022 |
| meetingbank | 51 | 100% | +0.129 | +0.122 | +0.122 | +0.012 | +0.012 |
| mmlu | 2700 | 72% | +0.029 | +0.031 | +0.031 | -0.023 | -0.029 |
| samsum | 156 | 31% | +0.090 | +0.090 | +0.081 | +0.002 | +0.005 |
| squad_v1 | 900 | 21% | -0.001 | -0.001 | +0.000 | -0.006 | -0.008 |
| squad_v2 | 1800 | 3% | -0.007 | -0.009 | +0.006 | -0.041 | -0.060 |
| triviaqa_nocontext | 1800 | 85% | +0.002 | +0.001 | +0.002 | -0.005 | -0.011 |
| wikitablequestions | 1800 | 89% | +0.121 | +0.144 | +0.147 | -0.029 | -0.036 |
| xlam_function_calling | 1800 | 35% | +0.018 | +0.022 | +0.023 | -0.013 | -0.013 |
