# Scaling the accuracy score by time: quick validation check

n = 4,479 validation questions (shipped artifact's calib.npz). score = q x (1 + X (time score - mean)); time score = 1 - log2(slowdown)/3, clipped to [0, 1]. Differences vs the old per-second rule, paired bootstrap; * p < 0.05, ** p < 0.01. No hallucination penalty in any row. Validation only (quick screen).

User's demo case (+0.10 quality for 11.8 s -> 31.4 s; 0.6B 0.37 @ 3.8 s, coder 0.45 @ 6.6 s, 1.7B 0.51, 4B 0.61, granite 0.54 @ 38.4 s): the 4B stays ahead up to about X = 35%; from X = 40% the 1.7B or the coder wins.

| rule | quality | vs old | mean s | p90 s | 0.6B | 1.7B | 4B | coder | granite |
|---|---|---|---|---|---|---|---|---|---|
| old per-second rule (lam 0.0173) | 0.566 |  | 10.4 | 18.5 | 18% | 42% | 18% | 10% | 12% |
| scaled X = 10% | 0.664 | +0.098** | 25.2 | 53.8 | 0% | 1% | 88% | 0% | 11% |
| scaled X = 20% | 0.663 | +0.097** | 24.7 | 53.1 | 0% | 3% | 81% | 1% | 15% |
| scaled X = 30% | 0.647 | +0.082** | 21.5 | 50.1 | 1% | 18% | 61% | 7% | 14% |
| scaled X = 40% | 0.627 | +0.061** | 17.4 | 44.7 | 4% | 34% | 36% | 11% | 14% |
| scaled X = 50% | 0.593 | +0.027** | 14.5 | 33.5 | 8% | 48% | 20% | 13% | 11% |
| scaled X = 75% | 0.525 | -0.041** | 9.6 | 22.1 | 24% | 53% | 4% | 18% | 1% |
| scaled X = 100% | 0.477 | -0.089** | 7.6 | 19.9 | 44% | 38% | 0% | 18% | 0% |
