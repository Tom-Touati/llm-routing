# Error analysis (cross-validated, out-of-fold predictions)

## 1. Where is the routable signal?

Adding the same number to every model's score for a prompt never changes which model is picked, so only *relative* quality (score minus the prompt's mean over models) matters for routing.

| component | variance | share |
|---|---|---|
| total (per prompt x model) | 0.2357 | 100% |
| prompt difficulty (mean over models) | 0.1288 | 55% |
| relative quality | 0.1069 | 45% |
| - of which between datasets (what topic routing can see) | 0.0130 | 6% |
| - of which within dataset (what a learned router must add) | 0.0938 | 40% |

## 2. Out-of-fold R^2 on relative quality

R^2 of each router's predicted relative quality (prediction minus its mean over models) against the realised relative quality; 'within' is computed after removing each dataset's mean, i.e. only the part topic routing cannot see.

| family | R^2 relative | R^2 within dataset |
|---|---|---|
| topic_trained | +0.1021 | -0.0052 |
| topic_gold | +0.1038 | -0.0049 |
| knn | +0.0976 | -0.0121 |
| cluster | +0.1002 | -0.0105 |
| topic_plus | +0.0990 | -0.0166 |
| mlp | +0.0787 | -0.0407 |
| resid_knn | +0.1011 | -0.0121 |
| resid_ridge | +0.1034 | -0.0085 |
| resid_mlp | +0.0976 | -0.0164 |
| resid_gbm | +0.0899 | -0.0297 |
| stack | +0.1023 | -0.0092 |
| fine_topic | +0.1071 | -0.0099 |
| fine_resid_ridge | +0.1061 | -0.0111 |
| fine_resid_knn | +0.1053 | -0.0108 |
| b_fine2 | +0.1071 | -0.0095 |
| b_fine3 | +0.1062 | -0.0087 |
| b_all4 | +0.1057 | -0.0089 |

## 3. Per-prompt decisions at a mid-latency operating point (lam = 0.00617)

### topic_gold vs topic_trained (latency 21.1s vs 20.5s; quality 0.6258 vs 0.6250)

Different model chosen on 12% of prompts; of those, topic_gold better on 60, worse on 37, tie on 235 (net +23 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 45 | 6 | 4 | +2 |
| developer | 463 | 72 | 8 | 9 | -1 |
| drafting_rewriting | 278 | 1 | 0 | 1 | -1 |
| general_knowledge | 514 | 2 | 0 | 0 | +0 |
| knowledge_qa_context | 391 | 62 | 10 | 7 | +3 |
| tool_calling | 391 | 91 | 3 | 8 | -5 |
| triage_extraction | 313 | 59 | 33 | 8 | +25 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 7% | -2 |
| Q2 | 0.723-0.797 | 12% | +14 |
| Q3 | 0.797-0.906 | 15% | +3 |
| Q4 | 0.906-1 | 12% | +8 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 3% | +2 |
| Q2 | 90-179 | 6% | -3 |
| Q3 | 180-439 | 17% | -4 |
| Q4 | 441-2.82e+03 | 20% | +28 |

Model swaps (topic_trained choice -> topic_gold choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-1.7b | qwen3-4b | 107 | 40 | 13 | +27 |
| qwen3-4b | granite-4.2-3b | 52 | 6 | 7 | -1 |
| qwen3-4b | qwen2.5-coder-1.5b | 43 | 4 | 5 | -1 |
| qwen3-4b | qwen3-1.7b | 42 | 1 | 5 | -4 |
| qwen3-1.7b | qwen3-0.6b | 33 | 0 | 3 | -3 |
| qwen2.5-coder-1.5b | qwen3-4b | 30 | 4 | 4 | +0 |
| qwen2.5-coder-1.5b | qwen3-1.7b | 9 | 2 | 0 | +2 |
| qwen3-1.7b | granite-4.2-3b | 9 | 3 | 0 | +3 |
| qwen2.5-coder-1.5b | qwen3-0.6b | 7 | 0 | 0 | +0 |

### knn vs topic_trained (latency 20.7s vs 20.5s; quality 0.6332 vs 0.6250)

Different model chosen on 36% of prompts; of those, knn better on 145, worse on 124, tie on 783 (net +21 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 91 | 10 | 11 | -1 |
| developer | 463 | 229 | 32 | 18 | +14 |
| drafting_rewriting | 278 | 158 | 12 | 29 | -17 |
| general_knowledge | 514 | 18 | 0 | 4 | -4 |
| knowledge_qa_context | 391 | 281 | 51 | 29 | +22 |
| tool_calling | 391 | 161 | 18 | 6 | +12 |
| triage_extraction | 313 | 114 | 22 | 27 | -5 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 16% | -3 |
| Q2 | 0.723-0.797 | 31% | -8 |
| Q3 | 0.797-0.906 | 42% | +7 |
| Q4 | 0.906-1 | 57% | +25 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 29% | -15 |
| Q2 | 90-179 | 27% | +12 |
| Q3 | 180-439 | 56% | +23 |
| Q4 | 441-2.82e+03 | 35% | +1 |

Model swaps (topic_trained choice -> knn choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 307 | 50 | 32 | +18 |
| qwen3-4b | qwen3-1.7b | 210 | 17 | 46 | -29 |
| qwen3-1.7b | qwen3-4b | 193 | 29 | 12 | +17 |
| qwen2.5-coder-1.5b | qwen3-4b | 160 | 24 | 9 | +15 |
| qwen3-1.7b | granite-4.2-3b | 82 | 17 | 13 | +4 |
| qwen3-4b | qwen2.5-coder-1.5b | 34 | 5 | 6 | -1 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 21 | 2 | 2 | +0 |
| qwen3-0.6b | qwen3-1.7b | 12 | 1 | 0 | +1 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 12 | 0 | 1 | -1 |
| qwen2.5-coder-1.5b | qwen3-1.7b | 8 | 0 | 2 | -2 |

### cluster vs topic_trained (latency 20.7s vs 20.5s; quality 0.6357 vs 0.6250)

Different model chosen on 33% of prompts; of those, cluster better on 140, worse on 108, tie on 705 (net +32 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 77 | 9 | 8 | +1 |
| developer | 463 | 211 | 26 | 19 | +7 |
| drafting_rewriting | 278 | 136 | 12 | 24 | -12 |
| general_knowledge | 514 | 2 | 0 | 0 | +0 |
| knowledge_qa_context | 391 | 292 | 61 | 29 | +32 |
| tool_calling | 391 | 150 | 18 | 6 | +12 |
| triage_extraction | 313 | 85 | 14 | 22 | -8 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 12% | +6 |
| Q2 | 0.723-0.797 | 26% | -5 |
| Q3 | 0.797-0.906 | 41% | +3 |
| Q4 | 0.906-1 | 54% | +28 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 25% | -12 |
| Q2 | 90-179 | 24% | +10 |
| Q3 | 180-439 | 52% | +23 |
| Q4 | 441-2.82e+03 | 31% | +11 |

Model swaps (topic_trained choice -> cluster choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 283 | 52 | 31 | +21 |
| qwen3-4b | qwen3-1.7b | 174 | 15 | 34 | -19 |
| qwen3-1.7b | qwen3-4b | 166 | 21 | 7 | +14 |
| qwen2.5-coder-1.5b | qwen3-4b | 165 | 23 | 13 | +10 |
| qwen3-1.7b | granite-4.2-3b | 92 | 21 | 15 | +6 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 21 | 0 | 2 | -2 |
| qwen3-4b | qwen2.5-coder-1.5b | 20 | 3 | 4 | -1 |
| qwen3-0.6b | qwen3-1.7b | 19 | 4 | 1 | +3 |
| qwen2.5-coder-1.5b | qwen3-1.7b | 6 | 0 | 0 | +0 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 5 | 1 | 1 | +0 |

### topic_plus vs topic_trained (latency 19.9s vs 20.5s; quality 0.6267 vs 0.6250)

Different model chosen on 36% of prompts; of those, topic_plus better on 140, worse on 130, tie on 772 (net +10 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 120 | 14 | 12 | +2 |
| developer | 463 | 176 | 20 | 15 | +5 |
| drafting_rewriting | 278 | 151 | 11 | 32 | -21 |
| general_knowledge | 514 | 33 | 1 | 0 | +1 |
| knowledge_qa_context | 391 | 315 | 62 | 30 | +32 |
| tool_calling | 391 | 177 | 8 | 17 | -9 |
| triage_extraction | 313 | 70 | 24 | 24 | +0 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 19% | -7 |
| Q2 | 0.723-0.797 | 33% | -12 |
| Q3 | 0.797-0.906 | 42% | -6 |
| Q4 | 0.906-1 | 50% | +35 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 30% | -19 |
| Q2 | 90-179 | 23% | +1 |
| Q3 | 180-439 | 47% | +9 |
| Q4 | 441-2.82e+03 | 44% | +19 |

Model swaps (topic_trained choice -> topic_plus choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 241 | 42 | 22 | +20 |
| qwen3-4b | qwen3-1.7b | 207 | 12 | 33 | -21 |
| qwen3-1.7b | qwen3-4b | 136 | 23 | 6 | +17 |
| qwen2.5-coder-1.5b | qwen3-4b | 110 | 13 | 6 | +7 |
| qwen3-1.7b | granite-4.2-3b | 92 | 30 | 11 | +19 |
| qwen3-1.7b | qwen3-0.6b | 84 | 2 | 15 | -13 |
| qwen3-4b | qwen2.5-coder-1.5b | 60 | 7 | 13 | -6 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 55 | 9 | 14 | -5 |
| qwen3-4b | qwen3-0.6b | 34 | 1 | 10 | -9 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 10 | 0 | 0 | +0 |

### mlp vs topic_trained (latency 20.6s vs 20.5s; quality 0.6163 vs 0.6250)

Different model chosen on 46% of prompts; of those, mlp better on 178, worse on 181, tie on 962 (net -3 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 191 | 13 | 23 | -10 |
| developer | 463 | 285 | 24 | 30 | -6 |
| drafting_rewriting | 278 | 159 | 17 | 36 | -19 |
| general_knowledge | 514 | 94 | 7 | 16 | -9 |
| knowledge_qa_context | 391 | 268 | 50 | 26 | +24 |
| tool_calling | 391 | 218 | 20 | 25 | -5 |
| triage_extraction | 313 | 106 | 47 | 25 | +22 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 33% | -14 |
| Q2 | 0.723-0.797 | 45% | -11 |
| Q3 | 0.797-0.906 | 57% | +7 |
| Q4 | 0.906-1 | 48% | +15 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 44% | -21 |
| Q2 | 90-179 | 38% | -15 |
| Q3 | 180-439 | 50% | -5 |
| Q4 | 441-2.82e+03 | 51% | +38 |

Model swaps (topic_trained choice -> mlp choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 297 | 42 | 35 | +7 |
| qwen3-4b | qwen3-1.7b | 271 | 19 | 49 | -30 |
| qwen3-1.7b | qwen3-4b | 164 | 34 | 9 | +25 |
| qwen2.5-coder-1.5b | qwen3-4b | 126 | 11 | 10 | +1 |
| qwen3-1.7b | granite-4.2-3b | 121 | 37 | 16 | +21 |
| qwen3-4b | qwen2.5-coder-1.5b | 96 | 9 | 18 | -9 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 88 | 18 | 19 | -1 |
| qwen3-4b | qwen3-0.6b | 41 | 3 | 11 | -8 |
| qwen3-1.7b | qwen3-0.6b | 39 | 0 | 8 | -8 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 32 | 2 | 6 | -4 |

### resid_knn vs topic_trained (latency 20.3s vs 20.5s; quality 0.6330 vs 0.6250)

Different model chosen on 35% of prompts; of those, resid_knn better on 146, worse on 120, tie on 745 (net +26 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 68 | 7 | 5 | +2 |
| developer | 463 | 218 | 26 | 19 | +7 |
| drafting_rewriting | 278 | 154 | 12 | 28 | -16 |
| general_knowledge | 514 | 13 | 0 | 6 | -6 |
| knowledge_qa_context | 391 | 291 | 56 | 28 | +28 |
| tool_calling | 391 | 150 | 15 | 6 | +9 |
| triage_extraction | 313 | 117 | 30 | 28 | +2 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 14% | -3 |
| Q2 | 0.723-0.797 | 30% | -3 |
| Q3 | 0.797-0.906 | 40% | +1 |
| Q4 | 0.906-1 | 56% | +31 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 29% | -18 |
| Q2 | 90-179 | 25% | +5 |
| Q3 | 180-439 | 54% | +27 |
| Q4 | 441-2.82e+03 | 33% | +12 |

Model swaps (topic_trained choice -> resid_knn choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 304 | 51 | 32 | +19 |
| qwen3-4b | qwen3-1.7b | 194 | 15 | 38 | -23 |
| qwen3-1.7b | qwen3-4b | 174 | 30 | 9 | +21 |
| qwen2.5-coder-1.5b | qwen3-4b | 141 | 21 | 8 | +13 |
| qwen3-1.7b | granite-4.2-3b | 68 | 20 | 12 | +8 |
| qwen3-4b | qwen2.5-coder-1.5b | 45 | 5 | 10 | -5 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 28 | 2 | 8 | -6 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 22 | 1 | 1 | +0 |
| qwen3-4b | qwen3-0.6b | 9 | 0 | 1 | -1 |
| qwen3-1.7b | qwen3-0.6b | 8 | 0 | 0 | +0 |

### resid_ridge vs topic_trained (latency 21.2s vs 20.5s; quality 0.6387 vs 0.6250)

Different model chosen on 31% of prompts; of those, resid_ridge better on 149, worse on 93, tie on 658 (net +56 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 93 | 13 | 7 | +6 |
| developer | 463 | 183 | 26 | 16 | +10 |
| drafting_rewriting | 278 | 128 | 10 | 22 | -12 |
| general_knowledge | 514 | 5 | 1 | 0 | +1 |
| knowledge_qa_context | 391 | 336 | 64 | 30 | +34 |
| tool_calling | 391 | 96 | 8 | 5 | +3 |
| triage_extraction | 313 | 59 | 27 | 13 | +14 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 6% | -2 |
| Q2 | 0.723-0.797 | 26% | +5 |
| Q3 | 0.797-0.906 | 41% | +17 |
| Q4 | 0.906-1 | 51% | +36 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 22% | -10 |
| Q2 | 90-179 | 19% | +9 |
| Q3 | 180-439 | 42% | +21 |
| Q4 | 441-2.82e+03 | 41% | +36 |

Model swaps (topic_trained choice -> resid_ridge choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 231 | 39 | 19 | +20 |
| qwen3-1.7b | qwen3-4b | 164 | 26 | 6 | +20 |
| qwen2.5-coder-1.5b | qwen3-4b | 156 | 24 | 11 | +13 |
| qwen3-4b | qwen3-1.7b | 141 | 11 | 26 | -15 |
| qwen3-1.7b | granite-4.2-3b | 136 | 42 | 16 | +26 |
| qwen3-4b | qwen2.5-coder-1.5b | 29 | 4 | 6 | -2 |
| qwen3-1.7b | qwen3-0.6b | 19 | 0 | 3 | -3 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 12 | 3 | 4 | -1 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 4 | 0 | 0 | +0 |
| qwen2.5-coder-1.5b | qwen3-1.7b | 2 | 0 | 0 | +0 |

### resid_mlp vs topic_trained (latency 20.7s vs 20.5s; quality 0.6296 vs 0.6250)

Different model chosen on 37% of prompts; of those, resid_mlp better on 146, worse on 126, tie on 782 (net +20 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 102 | 11 | 13 | -2 |
| developer | 463 | 216 | 17 | 19 | -2 |
| drafting_rewriting | 278 | 143 | 12 | 27 | -15 |
| general_knowledge | 514 | 20 | 0 | 2 | -2 |
| knowledge_qa_context | 391 | 270 | 52 | 24 | +28 |
| tool_calling | 391 | 173 | 17 | 11 | +6 |
| triage_extraction | 313 | 130 | 37 | 30 | +7 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 17% | +0 |
| Q2 | 0.723-0.797 | 35% | -3 |
| Q3 | 0.797-0.906 | 43% | -7 |
| Q4 | 0.906-1 | 51% | +30 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 28% | -19 |
| Q2 | 90-179 | 27% | -1 |
| Q3 | 180-439 | 50% | +18 |
| Q4 | 441-2.82e+03 | 41% | +22 |

Model swaps (topic_trained choice -> resid_mlp choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 269 | 43 | 27 | +16 |
| qwen3-4b | qwen3-1.7b | 201 | 15 | 38 | -23 |
| qwen3-1.7b | qwen3-4b | 183 | 28 | 8 | +20 |
| qwen2.5-coder-1.5b | qwen3-4b | 140 | 13 | 13 | +0 |
| qwen3-1.7b | granite-4.2-3b | 91 | 27 | 15 | +12 |
| qwen3-4b | qwen2.5-coder-1.5b | 53 | 4 | 8 | -4 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 46 | 10 | 11 | -1 |
| qwen3-1.7b | qwen3-0.6b | 22 | 1 | 2 | -1 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 19 | 1 | 0 | +1 |
| qwen3-4b | qwen3-0.6b | 14 | 0 | 4 | -4 |

### resid_gbm vs topic_trained (latency 20.9s vs 20.5s; quality 0.6285 vs 0.6250)

Different model chosen on 43% of prompts; of those, resid_gbm better on 172, worse on 146, tie on 912 (net +26 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 124 | 13 | 15 | -2 |
| developer | 463 | 251 | 27 | 21 | +6 |
| drafting_rewriting | 278 | 151 | 8 | 27 | -19 |
| general_knowledge | 514 | 38 | 1 | 6 | -5 |
| knowledge_qa_context | 391 | 293 | 56 | 24 | +32 |
| tool_calling | 391 | 193 | 16 | 15 | +1 |
| triage_extraction | 313 | 180 | 51 | 38 | +13 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 20% | -2 |
| Q2 | 0.723-0.797 | 42% | -8 |
| Q3 | 0.797-0.906 | 49% | +9 |
| Q4 | 0.906-1 | 60% | +27 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 33% | -15 |
| Q2 | 90-179 | 31% | -3 |
| Q3 | 180-439 | 58% | +8 |
| Q4 | 441-2.82e+03 | 49% | +36 |

Model swaps (topic_trained choice -> resid_gbm choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 322 | 42 | 34 | +8 |
| qwen3-4b | qwen3-1.7b | 221 | 10 | 37 | -27 |
| qwen3-1.7b | qwen3-4b | 183 | 32 | 11 | +21 |
| qwen2.5-coder-1.5b | qwen3-4b | 118 | 21 | 7 | +14 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 91 | 22 | 18 | +4 |
| qwen3-1.7b | granite-4.2-3b | 81 | 32 | 10 | +22 |
| qwen3-4b | qwen2.5-coder-1.5b | 61 | 4 | 9 | -5 |
| qwen3-1.7b | qwen3-0.6b | 53 | 3 | 6 | -3 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 47 | 4 | 6 | -2 |
| qwen3-4b | qwen3-0.6b | 29 | 1 | 7 | -6 |

### stack vs topic_trained (latency 20.5s vs 20.5s; quality 0.6342 vs 0.6250)

Different model chosen on 37% of prompts; of those, stack better on 141, worse on 124, tie on 799 (net +17 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 176 | 20 | 16 | +4 |
| developer | 463 | 206 | 29 | 15 | +14 |
| drafting_rewriting | 278 | 154 | 10 | 31 | -21 |
| general_knowledge | 514 | 8 | 0 | 2 | -2 |
| knowledge_qa_context | 391 | 316 | 57 | 30 | +27 |
| tool_calling | 391 | 106 | 11 | 6 | +5 |
| triage_extraction | 313 | 98 | 14 | 24 | -10 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 12% | -8 |
| Q2 | 0.723-0.797 | 30% | -12 |
| Q3 | 0.797-0.906 | 44% | +9 |
| Q4 | 0.906-1 | 61% | +28 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 30% | -21 |
| Q2 | 90-179 | 28% | +5 |
| Q3 | 180-439 | 50% | +24 |
| Q4 | 441-2.82e+03 | 40% | +9 |

Model swaps (topic_trained choice -> stack choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 297 | 47 | 30 | +17 |
| qwen3-4b | qwen3-1.7b | 226 | 15 | 47 | -32 |
| qwen3-1.7b | qwen3-4b | 198 | 32 | 12 | +20 |
| qwen2.5-coder-1.5b | qwen3-4b | 154 | 23 | 9 | +14 |
| qwen3-1.7b | granite-4.2-3b | 84 | 16 | 13 | +3 |
| qwen3-4b | qwen2.5-coder-1.5b | 36 | 5 | 5 | +0 |
| qwen3-4b | qwen3-0.6b | 19 | 0 | 3 | -3 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 14 | 1 | 1 | +0 |
| qwen3-1.7b | qwen3-0.6b | 12 | 0 | 1 | -1 |
| qwen3-0.6b | qwen3-1.7b | 10 | 2 | 1 | +1 |

### fine_topic vs topic_trained (latency 20.9s vs 20.5s; quality 0.6349 vs 0.6250)

Different model chosen on 22% of prompts; of those, fine_topic better on 88, worse on 62, tie on 494 (net +26 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 57 | 6 | 4 | +2 |
| developer | 463 | 174 | 23 | 17 | +6 |
| drafting_rewriting | 278 | 2 | 1 | 1 | +0 |
| general_knowledge | 514 | 112 | 9 | 12 | -3 |
| knowledge_qa_context | 391 | 202 | 37 | 16 | +21 |
| tool_calling | 391 | 79 | 10 | 3 | +7 |
| triage_extraction | 313 | 18 | 2 | 9 | -7 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 20% | -1 |
| Q2 | 0.723-0.797 | 10% | +1 |
| Q3 | 0.797-0.906 | 23% | -2 |
| Q4 | 0.906-1 | 36% | +28 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 21% | +0 |
| Q2 | 90-179 | 18% | +3 |
| Q3 | 180-439 | 34% | +21 |
| Q4 | 441-2.82e+03 | 16% | +2 |

Model swaps (topic_trained choice -> fine_topic choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 193 | 34 | 16 | +18 |
| qwen3-4b | qwen3-1.7b | 136 | 11 | 23 | -12 |
| qwen2.5-coder-1.5b | qwen3-4b | 120 | 15 | 7 | +8 |
| qwen3-1.7b | qwen3-4b | 99 | 13 | 4 | +9 |
| qwen3-4b | qwen2.5-coder-1.5b | 59 | 9 | 10 | -1 |
| qwen3-0.6b | qwen3-1.7b | 18 | 4 | 1 | +3 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 9 | 1 | 1 | +0 |
| qwen2.5-coder-1.5b | qwen3-1.7b | 4 | 0 | 0 | +0 |
| qwen3-1.7b | granite-4.2-3b | 3 | 1 | 0 | +1 |
| granite-4.2-3b | qwen3-4b | 2 | 0 | 0 | +0 |

### fine_resid_ridge vs topic_trained (latency 21.2s vs 20.5s; quality 0.6378 vs 0.6250)

Different model chosen on 33% of prompts; of those, fine_resid_ridge better on 139, worse on 100, tie on 712 (net +39 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 77 | 11 | 5 | +6 |
| developer | 463 | 195 | 22 | 18 | +4 |
| drafting_rewriting | 278 | 133 | 12 | 23 | -11 |
| general_knowledge | 514 | 45 | 5 | 5 | +0 |
| knowledge_qa_context | 391 | 339 | 67 | 26 | +41 |
| tool_calling | 391 | 120 | 9 | 6 | +3 |
| triage_extraction | 313 | 42 | 13 | 17 | -4 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 15% | -2 |
| Q2 | 0.723-0.797 | 27% | -7 |
| Q3 | 0.797-0.906 | 39% | +4 |
| Q4 | 0.906-1 | 52% | +44 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 29% | -11 |
| Q2 | 90-179 | 21% | +2 |
| Q3 | 180-439 | 44% | +23 |
| Q4 | 441-2.82e+03 | 39% | +25 |

Model swaps (topic_trained choice -> fine_resid_ridge choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-1.7b | qwen3-4b | 252 | 43 | 14 | +29 |
| qwen3-4b | granite-4.2-3b | 230 | 42 | 20 | +22 |
| qwen3-4b | qwen3-1.7b | 196 | 17 | 36 | -19 |
| qwen2.5-coder-1.5b | qwen3-4b | 153 | 19 | 9 | +10 |
| qwen3-1.7b | granite-4.2-3b | 38 | 12 | 4 | +8 |
| qwen3-4b | qwen2.5-coder-1.5b | 36 | 4 | 8 | -4 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 15 | 0 | 2 | -2 |
| qwen3-0.6b | qwen3-1.7b | 12 | 1 | 1 | +0 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 9 | 1 | 5 | -4 |
| qwen2.5-coder-1.5b | qwen3-1.7b | 4 | 0 | 0 | +0 |

### fine_resid_knn vs topic_trained (latency 20.3s vs 20.5s; quality 0.6364 vs 0.6250)

Different model chosen on 36% of prompts; of those, fine_resid_knn better on 154, worse on 121, tie on 775 (net +33 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 82 | 9 | 6 | +3 |
| developer | 463 | 233 | 29 | 21 | +8 |
| drafting_rewriting | 278 | 152 | 13 | 27 | -14 |
| general_knowledge | 514 | 45 | 5 | 8 | -3 |
| knowledge_qa_context | 391 | 287 | 59 | 25 | +34 |
| tool_calling | 391 | 161 | 17 | 8 | +9 |
| triage_extraction | 313 | 90 | 22 | 26 | -4 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 20% | +2 |
| Q2 | 0.723-0.797 | 30% | -7 |
| Q3 | 0.797-0.906 | 42% | +2 |
| Q4 | 0.906-1 | 54% | +36 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 34% | -16 |
| Q2 | 90-179 | 26% | +12 |
| Q3 | 180-439 | 53% | +28 |
| Q4 | 441-2.82e+03 | 34% | +9 |

Model swaps (topic_trained choice -> fine_resid_knn choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 283 | 55 | 27 | +28 |
| qwen3-4b | qwen3-1.7b | 228 | 19 | 43 | -24 |
| qwen3-1.7b | qwen3-4b | 205 | 34 | 15 | +19 |
| qwen2.5-coder-1.5b | qwen3-4b | 142 | 20 | 9 | +11 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 45 | 7 | 10 | -3 |
| qwen3-4b | qwen2.5-coder-1.5b | 44 | 7 | 9 | -2 |
| qwen3-1.7b | granite-4.2-3b | 38 | 9 | 5 | +4 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 36 | 2 | 3 | -1 |
| qwen3-0.6b | qwen3-1.7b | 10 | 0 | 0 | +0 |
| qwen3-4b | qwen3-0.6b | 6 | 0 | 0 | +0 |

### b_fine2 vs topic_trained (latency 20.1s vs 20.5s; quality 0.6370 vs 0.6250)

Different model chosen on 32% of prompts; of those, b_fine2 better on 133, worse on 100, tie on 683 (net +33 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 70 | 7 | 6 | +1 |
| developer | 463 | 198 | 25 | 16 | +9 |
| drafting_rewriting | 278 | 147 | 13 | 26 | -13 |
| general_knowledge | 514 | 43 | 5 | 8 | -3 |
| knowledge_qa_context | 391 | 284 | 60 | 23 | +37 |
| tool_calling | 391 | 123 | 12 | 4 | +8 |
| triage_extraction | 313 | 51 | 11 | 17 | -6 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 16% | +1 |
| Q2 | 0.723-0.797 | 26% | -10 |
| Q3 | 0.797-0.906 | 36% | +2 |
| Q4 | 0.906-1 | 49% | +40 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 31% | -15 |
| Q2 | 90-179 | 22% | +9 |
| Q3 | 180-439 | 46% | +27 |
| Q4 | 441-2.82e+03 | 28% | +12 |

Model swaps (topic_trained choice -> b_fine2 choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 247 | 47 | 21 | +26 |
| qwen3-4b | qwen3-1.7b | 213 | 17 | 44 | -27 |
| qwen3-1.7b | qwen3-4b | 192 | 32 | 11 | +21 |
| qwen2.5-coder-1.5b | qwen3-4b | 132 | 17 | 7 | +10 |
| qwen3-4b | qwen2.5-coder-1.5b | 47 | 7 | 8 | -1 |
| qwen3-1.7b | granite-4.2-3b | 28 | 8 | 3 | +5 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 21 | 1 | 2 | -1 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 13 | 3 | 4 | -1 |
| qwen3-0.6b | qwen3-1.7b | 10 | 0 | 0 | +0 |
| qwen2.5-coder-1.5b | qwen3-1.7b | 5 | 0 | 0 | +0 |

### b_fine3 vs topic_trained (latency 20.3s vs 20.5s; quality 0.6386 vs 0.6250)

Different model chosen on 30% of prompts; of those, b_fine3 better on 129, worse on 91, tie on 652 (net +38 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 64 | 6 | 4 | +2 |
| developer | 463 | 204 | 28 | 17 | +11 |
| drafting_rewriting | 278 | 144 | 12 | 26 | -14 |
| general_knowledge | 514 | 3 | 0 | 0 | +0 |
| knowledge_qa_context | 391 | 278 | 57 | 21 | +36 |
| tool_calling | 391 | 127 | 14 | 6 | +8 |
| triage_extraction | 313 | 52 | 12 | 17 | -5 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 11% | +1 |
| Q2 | 0.723-0.797 | 26% | -6 |
| Q3 | 0.797-0.906 | 36% | +7 |
| Q4 | 0.906-1 | 48% | +36 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 25% | -12 |
| Q2 | 90-179 | 23% | +11 |
| Q3 | 180-439 | 47% | +25 |
| Q4 | 441-2.82e+03 | 26% | +14 |

Model swaps (topic_trained choice -> b_fine3 choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 247 | 46 | 23 | +23 |
| qwen3-1.7b | qwen3-4b | 187 | 30 | 9 | +21 |
| qwen3-4b | qwen3-1.7b | 175 | 13 | 36 | -23 |
| qwen2.5-coder-1.5b | qwen3-4b | 160 | 24 | 9 | +15 |
| qwen3-4b | qwen2.5-coder-1.5b | 31 | 5 | 6 | -1 |
| qwen3-1.7b | granite-4.2-3b | 26 | 7 | 3 | +4 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 19 | 1 | 2 | -1 |
| qwen3-0.6b | qwen3-1.7b | 16 | 2 | 1 | +1 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 5 | 1 | 2 | -1 |
| qwen2.5-coder-1.5b | qwen3-1.7b | 4 | 0 | 0 | +0 |

### b_all4 vs topic_trained (latency 20.3s vs 20.5s; quality 0.6380 vs 0.6250)

Different model chosen on 31% of prompts; of those, b_all4 better on 132, worse on 94, tie on 671 (net +38 prompts).

| use case | n | differ | wins | losses | net |
|---|---|---|---|---|---|
| analyst | 536 | 65 | 5 | 4 | +1 |
| developer | 463 | 201 | 30 | 16 | +14 |
| drafting_rewriting | 278 | 145 | 12 | 25 | -13 |
| general_knowledge | 514 | 4 | 0 | 2 | -2 |
| knowledge_qa_context | 391 | 287 | 57 | 23 | +34 |
| tool_calling | 391 | 129 | 13 | 4 | +9 |
| triage_extraction | 313 | 66 | 15 | 20 | -5 |

By nearest-neighbour similarity quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 0.507-0.723 | 11% | +2 |
| Q2 | 0.723-0.797 | 26% | -8 |
| Q3 | 0.797-0.906 | 36% | +7 |
| Q4 | 0.906-1 | 51% | +37 |

By prompt tokens quartile:

| quartile | range | differ | net wins |
|---|---|---|---|
| Q1 | 25-89 | 26% | -12 |
| Q2 | 90-179 | 23% | +13 |
| Q3 | 180-439 | 48% | +25 |
| Q4 | 441-2.82e+03 | 27% | +12 |

Model swaps (topic_trained choice -> b_all4 choice), most frequent:

| rival picks | we pick | n | we win | we lose | net |
|---|---|---|---|---|---|
| qwen3-4b | granite-4.2-3b | 263 | 49 | 26 | +23 |
| qwen3-1.7b | qwen3-4b | 189 | 30 | 8 | +22 |
| qwen3-4b | qwen3-1.7b | 179 | 13 | 37 | -24 |
| qwen2.5-coder-1.5b | qwen3-4b | 155 | 24 | 8 | +16 |
| qwen3-4b | qwen2.5-coder-1.5b | 34 | 5 | 6 | -1 |
| qwen3-1.7b | granite-4.2-3b | 34 | 8 | 5 | +3 |
| qwen2.5-coder-1.5b | granite-4.2-3b | 14 | 1 | 2 | -1 |
| qwen3-0.6b | qwen3-1.7b | 12 | 0 | 0 | +0 |
| qwen3-1.7b | qwen2.5-coder-1.5b | 5 | 1 | 2 | -1 |
| qwen2.5-coder-1.5b | qwen3-1.7b | 4 | 0 | 0 | +0 |

## 4. Can routers tell when the 4B is needed? (qwen3-4b minus qwen3-1.7b)

Prompts where the two models disagree carry all the signal for this decision. AUC = how well the predicted advantage ranks prompts where the 4B succeeds and the 1.7B fails above the reverse.

| family | AUC (disagreements) | n |
|---|---|---|
| topic_trained | 0.516 | 596 |
| topic_gold | 0.510 | 596 |
| knn | 0.528 | 596 |
| cluster | 0.545 | 596 |
| topic_plus | 0.595 | 596 |
| mlp | 0.592 | 596 |
| resid_knn | 0.529 | 596 |
| resid_ridge | 0.576 | 596 |
| resid_mlp | 0.571 | 596 |
| resid_gbm | 0.537 | 596 |
| stack | 0.511 | 596 |
| fine_topic | 0.576 | 596 |
| fine_resid_ridge | 0.582 | 596 |
| fine_resid_knn | 0.571 | 596 |
| b_fine2 | 0.578 | 596 |
| b_fine3 | 0.577 | 596 |
| b_all4 | 0.565 | 596 |
