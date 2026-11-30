# Remote questions: recognise new kinds of request and send them to the heavier model

Leave one dataset out (16 folds, 4865 questions from the held-out datasets). Detector: local_knn5 (best of five, reports/remote/detectors.md). Threshold from the requirement: at most p of familiar questions flagged, set on validation. Two fallbacks for flagged questions: Qwen3-4B (balanced and accurate mode; fast mode keeps its latency promise and routes as usual), or topic routing (every mode). See the docstring of scripts/remote_questions.py.

- flag 10% of familiar: 38% of unseen-dataset questions caught; 11% of familiar held-out questions flagged
- flag 20% of familiar: 60% of unseen-dataset questions caught; 21% of familiar held-out questions flagged

## On questions from a never-seen dataset

| policy | fast | balanced | accurate | AUC (all speeds), gain vs topic (95% CI) |
|---|---|---|---|---|
| cluster | 0.507 · 10.5 s · 4B 5% | 0.573 · 14.9 s · 4B 45% | 0.654 · 29.1 s · 4B 93% | 0.6157, +0.0009 [-0.0011, +0.0028] |
| topic | 0.499 · 9.3 s · 4B 0% | 0.551 · 14.3 s · 4B 37% | 0.652 · 29.1 s · 4B 95% | 0.6148, +0.0000 [+0.0000, +0.0000] |
| always 4B | 0.656 · 28.9 s · 4B 100% | 0.656 · 28.9 s · 4B 100% | 0.656 · 28.9 s · 4B 100% | 0.6562, +0.0414 [+0.0372, +0.0456] |
| topic + difficulty, all questions | 0.499 · 9.3 s · 4B 0% | 0.552 · 14.3 s · 4B 35% | 0.652 · 29.1 s · 4B 94% | 0.6140, -0.0009 [-0.0014, -0.0003] |
| remote -> 4B (flag 10% of familiar) | 0.507 · 10.5 s · 4B 5% | 0.599 · 20.2 s · 4B 61% | 0.655 · 29.0 s · 4B 94% | 0.6172, +0.0024 [-0.0011, +0.0055] |
| remote -> topic routing (flag 10% of familiar) | 0.498 · 9.5 s · 4B 1% | 0.569 · 14.7 s · 4B 42% | 0.654 · 29.1 s · 4B 93% | 0.6162, +0.0013 [-0.0006, +0.0031] |
| remote -> topic + difficulty (flag 10% of familiar) | 0.498 · 9.5 s · 4B 1% | 0.568 · 14.6 s · 4B 40% | 0.654 · 29.1 s · 4B 93% | 0.6157, +0.0009 [-0.0012, +0.0026] |
| remote -> topic + difficulty, heavy x1.1 (flag 10% of familiar) | 0.498 · 9.5 s · 4B 1% | 0.577 · 15.2 s · 4B 48% | 0.655 · 29.0 s · 4B 94% | 0.6155, +0.0007 [-0.0015, +0.0027] |
| remote -> topic + difficulty, heavy x1.15 (flag 10% of familiar) | 0.498 · 9.5 s · 4B 1% | 0.578 · 15.3 s · 4B 49% | 0.655 · 29.0 s · 4B 94% | 0.6155, +0.0006 [-0.0016, +0.0027] |
| remote -> topic + difficulty, heavy x1.25 (flag 10% of familiar) | 0.498 · 9.5 s · 4B 1% | 0.578 · 15.6 s · 4B 50% | 0.655 · 29.0 s · 4B 94% | 0.6152, +0.0003 [-0.0020, +0.0025] |
| remote -> topic + difficulty, heavy x1.5 (flag 10% of familiar) | 0.498 · 9.5 s · 4B 1% | 0.582 · 16.5 s · 4B 54% | 0.655 · 29.0 s · 4B 94% | 0.6144, -0.0004 [-0.0029, +0.0018] |
| remote -> topic + difficulty, heavy x2.0 (flag 10% of familiar) | 0.498 · 9.5 s · 4B 1% | 0.593 · 18.8 s · 4B 59% | 0.655 · 29.0 s · 4B 94% | 0.6129, -0.0019 [-0.0045, +0.0004] |
| remote -> 4B (flag 20% of familiar) | 0.507 · 10.5 s · 4B 5% | 0.618 · 24.0 s · 4B 74% | 0.656 · 29.0 s · 4B 97% | 0.6262, +0.0114 [+0.0067, +0.0152] |
| remote -> topic routing (flag 20% of familiar) | 0.497 · 9.3 s · 4B 0% | 0.566 · 14.6 s · 4B 40% | 0.652 · 29.1 s · 4B 93% | 0.6155, +0.0007 [-0.0009, +0.0021] |
| remote -> topic + difficulty (flag 20% of familiar) | 0.497 · 9.3 s · 4B 0% | 0.566 · 14.5 s · 4B 38% | 0.652 · 29.1 s · 4B 93% | 0.6149, +0.0001 [-0.0016, +0.0016] |
| remote -> topic + difficulty, heavy x1.1 (flag 20% of familiar) | 0.497 · 9.3 s · 4B 0% | 0.580 · 15.5 s · 4B 51% | 0.656 · 29.0 s · 4B 97% | 0.6153, +0.0005 [-0.0018, +0.0026] |
| remote -> topic + difficulty, heavy x1.15 (flag 20% of familiar) | 0.497 · 9.3 s · 4B 0% | 0.582 · 15.8 s · 4B 53% | 0.656 · 29.0 s · 4B 97% | 0.6151, +0.0002 [-0.0022, +0.0024] |
| remote -> topic + difficulty, heavy x1.25 (flag 20% of familiar) | 0.497 · 9.3 s · 4B 0% | 0.582 · 16.3 s · 4B 56% | 0.656 · 29.0 s · 4B 97% | 0.6147, -0.0001 [-0.0026, +0.0022] |
| remote -> topic + difficulty, heavy x1.5 (flag 20% of familiar) | 0.497 · 9.3 s · 4B 0% | 0.588 · 17.7 s · 4B 61% | 0.656 · 29.0 s · 4B 97% | 0.6137, -0.0011 [-0.0037, +0.0013] |
| remote -> topic + difficulty, heavy x2.0 (flag 20% of familiar) | 0.497 · 9.3 s · 4B 0% | 0.605 · 21.7 s · 4B 70% | 0.656 · 29.0 s · 4B 97% | 0.6120, -0.0028 [-0.0055, -0.0003] |

AUC caveat: a speed budget below a policy's fastest point is credited with that point's quality, so always-4B's AUC is flattered; compare policies by mode.

## Cost on familiar questions (1,584 fresh-test questions)

| setting | flagged | fast | balanced | accurate |
|---|---|---|---|---|
| no detection | 0% | 0.506 · 7.9 s | 0.582 · 12.3 s | 0.657 · 27.8 s |
| flag 10% of familiar -> 4B | 14% | 0.506 · 7.9 s | 0.592 · 13.1 s | 0.657 · 27.8 s |
| flag 10% of familiar -> topic routing | 14% | 0.502 · 7.7 s | 0.580 · 12.2 s | 0.657 · 27.8 s |
| flag 10% of familiar -> topic + difficulty | 14% | 0.502 · 7.7 s | 0.579 · 12.1 s | 0.657 · 27.8 s |
| flag 10% of familiar -> topic + difficulty, heavy x1.1 | 14% | 0.502 · 7.7 s | 0.581 · 12.3 s | 0.657 · 27.8 s |
| flag 10% of familiar -> topic + difficulty, heavy x1.15 | 14% | 0.502 · 7.7 s | 0.582 · 12.4 s | 0.657 · 27.8 s |
| flag 10% of familiar -> topic + difficulty, heavy x1.25 | 14% | 0.502 · 7.7 s | 0.586 · 12.6 s | 0.657 · 27.8 s |
| flag 10% of familiar -> topic + difficulty, heavy x1.5 | 14% | 0.502 · 7.7 s | 0.590 · 12.8 s | 0.657 · 27.8 s |
| flag 10% of familiar -> topic + difficulty, heavy x2.0 | 14% | 0.502 · 7.7 s | 0.592 · 12.9 s | 0.657 · 27.8 s |
| flag 20% of familiar -> 4B | 26% | 0.506 · 7.9 s | 0.601 · 14.9 s | 0.658 · 27.8 s |
| flag 20% of familiar -> topic routing | 26% | 0.500 · 7.7 s | 0.579 · 12.2 s | 0.658 · 27.8 s |
| flag 20% of familiar -> topic + difficulty | 26% | 0.500 · 7.7 s | 0.579 · 12.1 s | 0.658 · 27.8 s |
| flag 20% of familiar -> topic + difficulty, heavy x1.1 | 26% | 0.500 · 7.7 s | 0.582 · 12.4 s | 0.658 · 27.8 s |
| flag 20% of familiar -> topic + difficulty, heavy x1.15 | 26% | 0.500 · 7.7 s | 0.584 · 12.6 s | 0.658 · 27.8 s |
| flag 20% of familiar -> topic + difficulty, heavy x1.25 | 26% | 0.500 · 7.7 s | 0.592 · 13.0 s | 0.658 · 27.8 s |
| flag 20% of familiar -> topic + difficulty, heavy x1.5 | 26% | 0.500 · 7.7 s | 0.599 · 13.5 s | 0.658 · 27.8 s |
| flag 20% of familiar -> topic + difficulty, heavy x2.0 | 26% | 0.500 · 7.7 s | 0.601 · 14.3 s | 0.658 · 27.8 s |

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
