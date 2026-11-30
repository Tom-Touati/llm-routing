# Scaling the accuracy score by time: quick validation check

n = 4,479 validation questions (shipped artifact's calib.npz). score = q x (1 + X (2 time score - 1)): fastest x (1 + X), 8x slower or more x (1 - X); time score = 1 - log2(slowdown)/3, clipped to [0, 1]. Differences vs the old per-second rule, paired bootstrap; * p < 0.05, ** p < 0.01. No hallucination penalty in any row. Validation only (quick screen).

User's demo case (+0.10 quality for 11.8 s -> 31.4 s; 0.6B 0.37 @ 3.8 s, coder 0.45 @ 6.6 s, 1.7B 0.51, 4B 0.61, granite 0.54 @ 38.4 s).

| rule | quality | vs old | mean s | p90 s | 0.6B | 1.7B | 4B | coder | granite |
|---|---|---|---|---|---|---|---|---|---|
| old per-second rule (lam 0.0173) | 0.566 |  | 10.4 | 18.5 | 18% | 42% | 18% | 10% | 12% |
| scaled X = 10% | 0.663 | +0.097** | 24.7 | 53.1 | 0% | 3% | 81% | 1% | 15% |
| scaled X = 15% | 0.648 | +0.082** | 21.4 | 50.1 | 1% | 18% | 60% | 7% | 14% |
| scaled X = 20% | 0.627 | +0.061** | 17.4 | 44.7 | 4% | 34% | 36% | 11% | 14% |
| scaled X = 22% | 0.607 | +0.042** | 15.5 | 37.3 | 6% | 45% | 25% | 12% | 12% |
| scaled X = 25% | 0.587 | +0.021** | 13.8 | 32.4 | 9% | 49% | 19% | 13% | 11% |
| scaled X = 28% | 0.561 | -0.004 | 12.1 | 27.0 | 15% | 50% | 14% | 14% | 7% |
| scaled X = 30% | 0.543 | -0.023** | 10.7 | 23.5 | 20% | 52% | 10% | 15% | 3% |
| scaled X = 35% | 0.530 | -0.036** | 9.7 | 22.1 | 23% | 53% | 5% | 17% | 2% |
| scaled X = 40% | 0.511 | -0.055** | 8.8 | 21.6 | 30% | 49% | 1% | 18% | 1% |
| scaled X = 50% | 0.477 | -0.089** | 7.6 | 19.9 | 45% | 38% | 0% | 17% | 0% |
