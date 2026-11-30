# Economy mode: the difficulty head

P(model answers right) = sigmoid(slope x (ability - difficulty(question))), difficulty predicted from the question's embedding and simple features (src/llm_router/routers/irt.py). Economy picks the cheapest model whose chance is within a margin of the best. Requirement: economy keeps >= 95% of balanced mode's quality on validation; margin 0.12 (validation grid below). Paired bootstrap; * p < 0.05, ** p < 0.01. Trained on waves 1-2.

## fresh test (1,584 held-out questions)

- economy vs balanced: quality 0.603 vs 0.551 (+0.052** [+0.030, +0.074], 109%), seconds 22.8 vs 10.5 (+12.3** [+11.3, +13.3])
- economy vs always the fastest model: quality 0.603 vs 0.395 (+0.208** [+0.181, +0.234], 153%), seconds 22.8 vs 4.0 (+18.8** [+17.8, +19.8])
- difficulty (0-10) vs the share of models that solved the question: correlation -0.29
- path AUC with the difficulty head as the quality predictor 0.6055 vs the router's 0.6095
- model usage, economy: qwen3-0.6b 1%, qwen3-1.7b 29%, qwen3-4b 30%, qwen2.5-coder-1.5b 3%, granite-4.2-3b 35%
- model usage, balanced: qwen3-0.6b 17%, qwen3-1.7b 38%, qwen3-4b 22%, qwen2.5-coder-1.5b 18%, granite-4.2-3b 5%

## never-used datasets (3,355 held-out questions)

- economy vs balanced: quality 0.701 vs 0.731 (-0.030** [-0.042, -0.016], 96%), seconds 13.3 vs 8.7 (+4.6** [+4.0, +5.3])
- economy vs always the fastest model: quality 0.701 vs 0.549 (+0.152** [+0.134, +0.170], 128%), seconds 13.3 vs 2.1 (+11.3** [+10.6, +11.9])
- difficulty (0-10) vs the share of models that solved the question: correlation -0.24
- path AUC with the difficulty head as the quality predictor 0.7667 vs the router's 0.7406
- model usage, economy: qwen3-0.6b 1%, qwen3-1.7b 61%, qwen3-4b 7%, qwen2.5-coder-1.5b 3%, granite-4.2-3b 28%
- model usage, balanced: qwen3-0.6b 0%, qwen3-1.7b 49%, qwen3-4b 35%, qwen2.5-coder-1.5b 7%, granite-4.2-3b 9%

## Validation grid

| margin | quality | seconds | share of balanced quality |
|---|---|---|---|
| 0.0 | 0.677 | 27.1 | 116% |
| 0.02 | 0.676 | 27.1 | 116% |
| 0.04 | 0.669 | 27.3 | 115% |
| 0.06 | 0.661 | 27.9 | 114% |
| 0.08 | 0.634 | 27.5 | 109% |
| 0.1 | 0.621 | 25.5 | 107% |
| 0.12 | 0.602 | 21.5 | 104% |
| 0.15 | 0.540 | 11.1 | 93% |
| 0.2 | 0.510 | 10.6 | 88% |
| 0.25 | 0.459 | 9.2 | 79% |
| 0.3 | 0.441 | 7.7 | 76% |
| 0.4 | 0.379 | 4.5 | 65% |
| 0.5 | 0.379 | 4.5 | 65% |
