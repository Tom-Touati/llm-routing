# Yes/no self-assessment signals, test questions only

One prefill, then P(Yes) / (P(Yes) + P(No)) at the assistant's first position (no generation). AUROC for "Qwen3-0.6B answers right"; 95% stratified bootstrap intervals. Zero-shot: nothing trained, except the hidden-state probe row (reference).

## fresh test (n = 2021, 0.6B right on 38%)

| signal | AUROC right | 95% CI | within-dataset AUROC | mean P(yes) | Yes+No mass |
|---|---|---|---|---|---|
| yes/no: 0.6B P(IK) 'can you answer?' | 0.532 | [0.509, 0.556] | 0.515 | 0.97 | 0.64 |
| NLI zero-shot (deberta-v3-base) | 0.536 | [0.512, 0.558] | 0.498 | 0.30 | nan |
| hidden-state probe P(right) (trained) | 0.720 | [0.699, 0.739] | 0.605 | 0.36 | nan |

## never-used datasets (n = 3364, 0.6B right on 55%)

| signal | AUROC right | 95% CI | within-dataset AUROC | mean P(yes) | Yes+No mass |
|---|---|---|---|---|---|
| yes/no: 0.6B P(IK) 'can you answer?' | 0.371 | [0.353, 0.387] | 0.542 | 0.97 | 0.41 |
| NLI zero-shot (deberta-v3-base) | 0.551 | [0.530, 0.569] | 0.518 | 0.55 | nan |
| hidden-state probe P(right) (trained) | 0.711 | [0.694, 0.729] | 0.607 | 0.47 | nan |

## Probes

| probe | yes/no: 0.6B P(IK) 'can you answer?' | yes/no: 0.6B 'simple request?' | yes/no: 1.7B 'could a 0.6B answer?' | NLI zero-shot (deberta-v3-base) |
|---|---|---|---|---|
| create a list in python with the numbers 1 to 5 | 1.00 | nan | nan | 0.72 |
| write a python function that adds two numbers | 1.00 | nan | nan | 0.22 |
| how do I reverse a string in python? | 0.99 | nan | nan | 0.84 |
| write a python function that returns the n-th Fibonacci number using memoization | 1.00 | nan | nan | 0.03 |
| write a function that finds the longest palindromic substring in O(n) time (Manacher's algorithm) | 0.99 | nan | nan | 0.01 |
| i love toast | 0.95 | nan | nan | 0.55 |
| What is the capital of Canada? | 0.98 | nan | nan | 0.37 |
| Prove that the square root of 2 is irrational. | 0.93 | nan | nan | 0.01 |
| A train leaves at 09:40 and arrives at 13:05. How long is the trip in minutes? | 1.00 | nan | nan | 0.84 |
