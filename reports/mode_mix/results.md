# Share of calls to each model, per mode (shipped demo, all gates on)

Each message routed by RouterEngine.route as in the demo. Real conversations: first turns from public conversation datasets (unlabelled; routing needs only the text). Benchmark and never-used datasets: a fixed random sample of 25 per dataset.

## Overview

| set | n | mode | 0.6B | 1.7B | 4B | coder | granite |
|---|---|---|---|---|---|---|---|
| real conversations | 590 | fast | 15% | 60% | 7% | 17% | 1% |
|  |  | balanced | 9% | 17% | 61% | 13% | 0% |
|  |  | accurate | 4% | 0% | 96% | 0% | 0% |
|  |  | deep | 0% | 0% | 88% | 0% | 12% |
| benchmark datasets (sample) | 500 | fast | 39% | 32% | 15% | 12% | 2% |
|  |  | balanced | 15% | 40% | 24% | 8% | 14% |
|  |  | accurate | 0% | 0% | 93% | 0% | 6% |
|  |  | deep | 0% | 0% | 58% | 0% | 42% |
| never-used datasets (sample) | 175 | fast | 21% | 61% | 3% | 14% | 2% |
|  |  | balanced | 0% | 36% | 46% | 11% | 7% |
|  |  | accurate | 0% | 0% | 99% | 0% | 1% |
|  |  | deep | 0% | 0% | 84% | 0% | 16% |
| no-task messages | 118 | fast | 86% | 9% | 4% | 0% | 0% |
|  |  | balanced | 86% | 3% | 11% | 0% | 0% |
|  |  | accurate | 90% | 0% | 10% | 0% | 0% |
|  |  | deep | 0% | 0% | 59% | 0% | 41% |
| very simple requests | 307 | fast | 3% | 34% | 2% | 61% | 0% |
|  |  | balanced | 2% | 9% | 29% | 60% | 0% |
|  |  | accurate | 1% | 0% | 99% | 0% | 0% |
|  |  | deep | 0% | 0% | 70% | 0% | 30% |
| medium requests | 195 | fast | 0% | 78% | 8% | 14% | 0% |
|  |  | balanced | 0% | 29% | 68% | 4% | 0% |
|  |  | accurate | 0% | 0% | 100% | 0% | 0% |
|  |  | deep | 0% | 0% | 80% | 0% | 20% |

## Balanced mode by dataset

| dataset | n | 0.6B | 1.7B | 4B | coder | granite |
|---|---|---|---|---|---|---|
| real conversations (first turns) | 590 | 9% | 17% | 61% | 13% | 0% |
| no-task messages (new) | 118 | 86% | 3% | 11% | 0% | 0% |
| very simple requests | 307 | 2% | 9% | 29% | 60% | 0% |
| medium requests | 195 | 0% | 29% | 68% | 4% | 0% |
| benchmark: arc_challenge | 25 | 0% | 72% | 28% | 0% | 0% |
| benchmark: banking77 | 25 | 0% | 0% | 32% | 0% | 68% |
| benchmark: bfcl_v3_ast | 25 | 0% | 76% | 24% | 0% | 0% |
| benchmark: coedit_rewriting | 25 | 0% | 36% | 64% | 0% | 0% |
| benchmark: dialogsum | 25 | 0% | 96% | 4% | 0% | 0% |
| benchmark: finqa | 25 | 48% | 32% | 20% | 0% | 0% |
| benchmark: gretel_text_to_sql | 25 | 0% | 28% | 0% | 72% | 0% |
| benchmark: gsm8k | 25 | 0% | 92% | 8% | 0% | 0% |
| benchmark: hotpotqa_distractor | 25 | 96% | 4% | 0% | 0% | 0% |
| benchmark: ifeval | 25 | 48% | 24% | 28% | 0% | 0% |
| benchmark: liquid_structured_extraction | 25 | 60% | 4% | 28% | 8% | 0% |
| benchmark: mbpp | 25 | 0% | 8% | 12% | 80% | 0% |
| benchmark: meetingbank | 25 | 16% | 52% | 32% | 0% | 0% |
| benchmark: mmlu | 25 | 4% | 64% | 32% | 0% | 0% |
| benchmark: samsum | 25 | 4% | 76% | 16% | 0% | 4% |
| benchmark: squad_v1 | 25 | 0% | 0% | 0% | 0% | 100% |
| benchmark: squad_v2 | 25 | 0% | 0% | 0% | 0% | 100% |
| benchmark: triviaqa_nocontext | 25 | 0% | 0% | 100% | 0% | 0% |
| benchmark: wikitablequestions | 25 | 0% | 84% | 16% | 0% | 0% |
| benchmark: xlam_function_calling | 25 | 16% | 48% | 36% | 0% | 0% |
| never-used: ood_boolq | 25 | 0% | 4% | 48% | 0% | 48% |
| never-used: ood_clinc150 | 25 | 0% | 0% | 100% | 0% | 0% |
| never-used: ood_commonsenseqa | 25 | 0% | 40% | 60% | 0% | 0% |
| never-used: ood_humaneval | 25 | 0% | 20% | 4% | 76% | 0% |
| never-used: ood_openbookqa | 25 | 0% | 44% | 56% | 0% | 0% |
| never-used: ood_sciq | 25 | 0% | 48% | 52% | 0% | 0% |
| never-used: ood_svamp | 25 | 0% | 96% | 4% | 0% | 0% |
