# Where is the lever? Headroom above topic routing

First wave, auto-graded, n=2886, out-of-fold predictions; path AUC over the same latency range. Topic routing = 0.5831.

## 1-2. Ladder, and the latency lever

| router | AUC (predicted latency) | AUC (true answer length) | gain vs topic |
|---|---|---|---|
| no_routing | 0.5700 | 0.5929 | -0.0131 |
| topic_trained | 0.5831 | 0.6055 | +0.0000 |
| fine_topic | 0.5869 | 0.6084 | +0.0038 |
| fine_resid_knn | 0.5947 | 0.6099 | +0.0116 |
| oracle |  | 0.7696 |  |

## 3. Granularity lever (true latency; quality from group averages)

| grouping | in-sample (ceiling) | cross-fitted (learnable) |
|---|---|---|
| use_case (8) | 0.6104 | 0.6049 |
| source (20) | 0.6170 | 0.6100 |
| kmeans 50 | 0.6224 | 0.6010 |
| kmeans 100 | 0.6334 | 0.5978 |
| kmeans 200 | 0.6485 | 0.5790 |
| kmeans 400 | 0.6675 | 0.5684 |
| kmeans 800 | 0.6895 | 0.5525 |
| per question (oracle) | 0.7696 |  |

## 4. Label noise

Oracle on single 0/1 draws 0.9334 vs a router that knows the success probabilities 0.6324: about 0.301 of the oracle's AUC is luck. Ceiling estimate 0.4686 (probabilities = isotonic-calibrated OOF predictions of the best learned router; they are smoother than the truth, so the inflation is an upper bound and the ceiling below a lower bound).

## 5. Model pool

| pool | oracle | topic | headroom |
|---|---|---|---|
| without qwen3-0.6b | 0.7748 | 0.6201 | 0.1546 |
| without qwen3-1.7b | 0.7504 | 0.5685 | 0.1819 |
| without qwen3-4b | 0.7329 | 0.5654 | 0.1674 |
| without qwen2.5-coder-1.5b | 0.7499 | 0.5774 | 0.1724 |
| without granite-4.2-3b | 0.7417 | 0.5717 | 0.1700 |

| use case | n | topic | best router | oracle | headroom |
|---|---|---|---|---|---|
| analyst | 536 | 0.5365 | 0.5438 | 0.7288 | 0.1923 |
| developer | 463 | 0.4989 | 0.4986 | 0.6771 | 0.1781 |
| drafting_rewriting | 278 | 0.7255 | 0.7063 | 0.8905 | 0.1650 |
| general_knowledge | 514 | 0.6413 | 0.6349 | 0.7995 | 0.1582 |
| knowledge_qa_context | 391 | 0.6483 | 0.7100 | 0.8720 | 0.2236 |
| tool_calling | 391 | 0.4783 | 0.4849 | 0.6130 | 0.1346 |
| triage_extraction | 313 | 0.5549 | 0.5834 | 0.7585 | 0.2036 |
