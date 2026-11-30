# Unfamiliar-question fallback weight under the shipped balanced rule (never-used datasets)

3,364 questions from the seven never-used datasets; the shipped routing system (never saw them); only the Qwen3-4B weight in the unfamiliar-question fallback changes. Paired bootstrap by dataset against the shipped x1.15 (* p < 0.05, ** p < 0.01).

| Qwen3-4B weight | quality | vs x1.15 | mean s | p90 s | flagged unfamiliar | quality on flagged | 4B share on flagged |
|---|---|---|---|---|---|---|---|
| x1 | 0.735 | -0.006** [-0.010, -0.002] | 9.0 | 16.3 | 44% | 0.652 | 47% |
| x1.05 | 0.740 | -0.001 [-0.002, +0.000] | 9.6 | 17.3 | 44% | 0.665 | 59% |
| x1.15 (shipped) | 0.741 |  | 9.7 | 17.5 | 44% | 0.667 | 60% |
