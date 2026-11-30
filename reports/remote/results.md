# Remote questions: recognise new kinds of request and send them to the heavier model

Leave one dataset out (16 folds, 4865 questions from the held-out datasets). Detector: local_knn5 (best of five, reports/remote/detectors.md). Threshold from the requirement: at most p of familiar questions flagged, set on validation. Two fallbacks for flagged questions: Qwen3-4B (balanced and accurate mode; fast mode keeps its latency promise and routes as usual), or topic routing (every mode). See the docstring of scripts/remote_questions.py.

- flag 10% of familiar: 38% of unseen-dataset questions caught; 11% of familiar held-out questions flagged
- flag 20% of familiar: 60% of unseen-dataset questions caught; 21% of familiar held-out questions flagged

## On questions from a never-seen dataset

| policy | fast | balanced | accurate | AUC (all speeds), gain vs topic (95% CI) |
|---|---|---|---|---|
| cluster | 0.463 · 10.2 s · 4B 7% | 0.554 · 14.4 s · 4B 41% | 0.654 · 27.0 s · 4B 92% | 0.5740, -0.0030 [-0.0054, -0.0008] |
| topic | 0.462 · 7.4 s · 4B 0% | 0.541 · 13.8 s · 4B 30% | 0.652 · 27.0 s · 4B 94% | 0.5770, +0.0000 [+0.0000, +0.0000] |
| always 4B | 0.656 · 27.4 s · 4B 100% | 0.656 · 27.4 s · 4B 100% | 0.656 · 27.4 s · 4B 100% | 0.6562, +0.0792 [+0.0730, +0.0860] |
| topic + difficulty, all questions | 0.462 · 7.4 s · 4B 0% | 0.531 · 13.2 s · 4B 26% | 0.652 · 27.0 s · 4B 94% | 0.5766, -0.0004 [-0.0012, +0.0003] |
| remote -> 4B (flag 10% of familiar) | 0.463 · 10.2 s · 4B 7% | 0.589 · 19.2 s · 4B 57% | 0.655 · 27.1 s · 4B 94% | 0.5741, -0.0029 [-0.0076, +0.0017] |
| remote -> topic routing (flag 10% of familiar) | 0.457 · 8.0 s · 4B 2% | 0.549 · 13.9 s · 4B 34% | 0.654 · 27.0 s · 4B 93% | 0.5783, +0.0013 [-0.0009, +0.0033] |
| remote -> topic + difficulty (flag 10% of familiar) | 0.457 · 8.0 s · 4B 2% | 0.544 · 13.6 s · 4B 32% | 0.654 · 27.0 s · 4B 93% | 0.5778, +0.0008 [-0.0014, +0.0029] |
| remote -> topic + difficulty, heavy x1.1 (flag 10% of familiar) | 0.457 · 8.0 s · 4B 2% | 0.557 · 14.7 s · 4B 43% | 0.655 · 27.1 s · 4B 94% | 0.5745, -0.0025 [-0.0049, -0.0003] |
| remote -> topic + difficulty, heavy x1.15 (flag 10% of familiar) | 0.457 · 8.0 s · 4B 2% | 0.559 · 14.9 s · 4B 45% | 0.655 · 27.1 s · 4B 94% | 0.5730, -0.0040 [-0.0065, -0.0016] |
| remote -> topic + difficulty, heavy x1.25 (flag 10% of familiar) | 0.457 · 8.0 s · 4B 2% | 0.560 · 15.2 s · 4B 47% | 0.655 · 27.1 s · 4B 94% | 0.5702, -0.0068 [-0.0096, -0.0041] |
| remote -> topic + difficulty, heavy x1.5 (flag 10% of familiar) | 0.457 · 8.0 s · 4B 2% | 0.568 · 16.4 s · 4B 51% | 0.655 · 27.1 s · 4B 94% | 0.5668, -0.0102 [-0.0133, -0.0070] |
| remote -> topic + difficulty, heavy x2.0 (flag 10% of familiar) | 0.457 · 8.0 s · 4B 2% | 0.582 · 18.4 s · 4B 55% | 0.655 · 27.1 s · 4B 94% | 0.5641, -0.0129 [-0.0164, -0.0095] |
| remote -> 4B (flag 20% of familiar) | 0.463 · 10.2 s · 4B 7% | 0.615 · 22.8 s · 4B 70% | 0.656 · 27.3 s · 4B 97% | 0.5906, +0.0136 [+0.0072, +0.0194] |
| remote -> topic routing (flag 20% of familiar) | 0.456 · 7.6 s · 4B 1% | 0.548 · 13.8 s · 4B 31% | 0.652 · 27.0 s · 4B 93% | 0.5775, +0.0005 [-0.0013, +0.0022] |
| remote -> topic + difficulty (flag 20% of familiar) | 0.456 · 7.6 s · 4B 1% | 0.541 · 13.4 s · 4B 29% | 0.652 · 27.0 s · 4B 93% | 0.5772, +0.0001 [-0.0018, +0.0019] |
| remote -> topic + difficulty, heavy x1.1 (flag 20% of familiar) | 0.456 · 7.6 s · 4B 1% | 0.559 · 15.2 s · 4B 47% | 0.656 · 27.3 s · 4B 97% | 0.5730, -0.0040 [-0.0066, -0.0016] |
| remote -> topic + difficulty, heavy x1.15 (flag 20% of familiar) | 0.456 · 7.6 s · 4B 1% | 0.562 · 15.4 s · 4B 50% | 0.656 · 27.3 s · 4B 97% | 0.5706, -0.0064 [-0.0093, -0.0038] |
| remote -> topic + difficulty, heavy x1.25 (flag 20% of familiar) | 0.456 · 7.6 s · 4B 1% | 0.565 · 16.0 s · 4B 53% | 0.656 · 27.3 s · 4B 97% | 0.5664, -0.0106 [-0.0138, -0.0076] |
| remote -> topic + difficulty, heavy x1.5 (flag 20% of familiar) | 0.456 · 7.6 s · 4B 1% | 0.579 · 17.9 s · 4B 60% | 0.656 · 27.3 s · 4B 97% | 0.5620, -0.0150 [-0.0187, -0.0115] |
| remote -> topic + difficulty, heavy x2.0 (flag 20% of familiar) | 0.456 · 7.6 s · 4B 1% | 0.604 · 21.4 s · 4B 68% | 0.656 · 27.3 s · 4B 97% | 0.5594, -0.0176 [-0.0217, -0.0138] |

AUC caveat: a speed budget below a policy's fastest point is credited with that point's quality, so always-4B's AUC is flattered; compare policies by mode.

## Cost on familiar questions (1,584 fresh-test questions)

| setting | flagged | fast | balanced | accurate |
|---|---|---|---|---|
| no detection | 0% | 0.466 · 7.0 s | 0.575 · 11.8 s | 0.657 · 25.6 s |
| flag 10% of familiar -> 4B | 14% | 0.466 · 7.0 s | 0.583 · 12.6 s | 0.657 · 25.6 s |
| flag 10% of familiar -> topic routing | 14% | 0.461 · 6.5 s | 0.570 · 11.6 s | 0.657 · 25.6 s |
| flag 10% of familiar -> topic + difficulty | 14% | 0.461 · 6.5 s | 0.571 · 11.5 s | 0.657 · 25.6 s |
| flag 10% of familiar -> topic + difficulty, heavy x1.1 | 14% | 0.461 · 6.5 s | 0.575 · 11.9 s | 0.657 · 25.6 s |
| flag 10% of familiar -> topic + difficulty, heavy x1.15 | 14% | 0.461 · 6.5 s | 0.577 · 12.0 s | 0.657 · 25.6 s |
| flag 10% of familiar -> topic + difficulty, heavy x1.25 | 14% | 0.461 · 6.5 s | 0.580 · 12.2 s | 0.657 · 25.6 s |
| flag 10% of familiar -> topic + difficulty, heavy x1.5 | 14% | 0.461 · 6.5 s | 0.581 · 12.3 s | 0.657 · 25.6 s |
| flag 10% of familiar -> topic + difficulty, heavy x2.0 | 14% | 0.461 · 6.5 s | 0.583 · 12.4 s | 0.657 · 25.6 s |
| flag 20% of familiar -> 4B | 26% | 0.466 · 7.0 s | 0.591 · 14.1 s | 0.658 · 25.6 s |
| flag 20% of familiar -> topic routing | 26% | 0.457 · 6.3 s | 0.568 · 11.6 s | 0.658 · 25.6 s |
| flag 20% of familiar -> topic + difficulty | 26% | 0.457 · 6.3 s | 0.571 · 11.4 s | 0.658 · 25.6 s |
| flag 20% of familiar -> topic + difficulty, heavy x1.1 | 26% | 0.457 · 6.3 s | 0.576 · 12.0 s | 0.658 · 25.6 s |
| flag 20% of familiar -> topic + difficulty, heavy x1.15 | 26% | 0.457 · 6.3 s | 0.582 · 12.3 s | 0.658 · 25.6 s |
| flag 20% of familiar -> topic + difficulty, heavy x1.25 | 26% | 0.457 · 6.3 s | 0.586 · 12.6 s | 0.658 · 25.6 s |
| flag 20% of familiar -> topic + difficulty, heavy x1.5 | 26% | 0.457 · 6.3 s | 0.590 · 13.2 s | 0.658 · 25.6 s |
| flag 20% of familiar -> topic + difficulty, heavy x2.0 | 26% | 0.457 · 6.3 s | 0.591 · 13.8 s | 0.658 · 25.6 s |

Per held-out dataset (caught at 10% / 20%):

- arc_challenge: 61% / 76% (n=225)
- banking77: 0% / 5% (n=364)
- bfcl_v3_ast: 29% / 51% (n=419)
- finqa: 50% / 76% (n=214)
- gretel_text_to_sql: 20% / 67% (n=396)
- gsm8k: 42% / 76% (n=360)
- hotpotqa_distractor: 28% / 74% (n=309)
- ifeval: 72% / 90% (n=305)
- liquid_structured_extraction: 73% / 95% (n=141)
- mbpp: 4% / 11% (n=281)
- mmlu: 71% / 85% (n=441)
- squad_v1: 4% / 24% (n=158)
- squad_v2: 1% / 7% (n=310)
- triviaqa_nocontext: 85% / 96% (n=312)
- wikitablequestions: 65% / 95% (n=308)
- xlam_function_calling: 20% / 44% (n=322)
