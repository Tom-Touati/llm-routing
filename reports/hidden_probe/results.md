# Hidden-state probe on Qwen3-0.6B (prompt as labelled)

Qwen3-0.6B reads the prompt once (prefill, no answer); a logistic regression on one layer's hidden state predicts (right) whether its answer will be right and (safe) whether it will do at least as well as the model the shipped router's balanced mode picks. Layer, pooling and regularisation chosen on an inner validation split of the training data. Paired stratified bootstrap; * p < 0.05, ** p < 0.01 (difference to the bge-small logistic baseline for AUROC; the 0.6B confidence row needs the answer first and is a reference only).

## Summary

- **The probe reads "will the 0.6B be right?" well**: AUROC 0.711 on the fresh test and 0.711 on the never-used datasets, against 0.623 / 0.614 for a logistic on the router's bge-small embedding (+0.088** / +0.096**). Within a dataset it is 0.618 / 0.606, where bge is at chance (0.52 / 0.50). Best layer: 16 of 28, last prompt token. The final layer (what llama.cpp's embedding output gives) is nearly as good: 0.710 / 0.689. It also beats the 0.6B's own confidence after answering (0.670 / 0.596).
- **It doesn't turn into routing gains.**
  - "Safe" target (the 0.6B at least as good as the balanced pick): AUROC 0.661** on the fresh test, 0.522 on the never-used datasets, no better than bge there.
  - Sending more questions to the 0.6B costs quality at every coverage. With a threshold chosen on training data for a loss of at most 0.01, only 2% of fresh-test questions (0% never-used) qualify.
  - The router's own estimate already reaches 14% on the fresh test at that loss, mostly questions it already sends to the 0.6B.
  - Plugged into the item-response head or as a within-cluster shift on the router, it changes path AUC by -0.0006 to -0.0015 (not significant).
- **Zero-shot anchors carry no signal.** All 6 variants (single anchor, mean of 5 easy anchors, easy minus hard, each with and without bge's query prefix) score AUROC 0.42-0.56, and the chosen variant is significantly worse than the bge logistic. The data-derived centroid contrast (all-five-right minus none-right) reaches 0.615 / 0.618 for "right", the same as the bge logistic, and is worse for "safe".
- Not finished: see the end of the file.

## fresh test (train 5405, test 1584)

0.6B right on 39% of test questions; at least as good as the balanced pick on 76%; balanced already picks the 0.6B for 10%.
Chosen: right -> last_16 (C=0.003), safe -> last_16 (C=0.03).

| score | AUROC right | within-dataset | AUROC safe | within-dataset | safe, where balanced picks another model | right vs bge | safe vs bge |
|---|---|---|---|---|---|---|---|
| probe (hidden state) | 0.711 | 0.618 | 0.661 | 0.586 | 0.622 | +0.088** [+0.060, +0.115] | +0.061** [+0.028, +0.092] |
| probe (final layer, last token) | 0.710 | 0.609 | 0.657 | 0.580 | 0.628 | +0.087** [+0.063, +0.116] | +0.058** [+0.028, +0.087] |
| bge-small embedding (logistic) | 0.623 | 0.521 | 0.600 | 0.509 | 0.577 | - | - |
| bge + hidden state | 0.697 | 0.592 | 0.639 | 0.563 | 0.603 | +0.074** [+0.054, +0.094] | +0.039** [+0.017, +0.063] |
| router's own estimate | 0.609 | 0.496 | 0.657 | 0.593 | 0.605 | -0.014 [-0.042, +0.012] | +0.057** [+0.024, +0.089] |
| zero-shot easy anchor | 0.556 | 0.485 | 0.497 | 0.490 | 0.472 | -0.067** [-0.103, -0.033] | -0.103** [-0.145, -0.058] |
| centroid: all-right minus none-right | 0.615 | 0.515 | 0.430 | 0.487 | 0.451 | -0.008 [-0.034, +0.019] | -0.169** [-0.220, -0.119] |
| 0.6B confidence (after answering) | 0.670 | 0.661 | 0.577 | 0.607 | 0.573 | +0.047* [+0.011, +0.083] | -0.022 [-0.064, +0.025] |

Zero-shot anchor variants (cosine of the bge-small embedding to anchor texts; no training): AUROC for the 0.6B right, inner validation / test; the starred variant was chosen on inner validation.

| anchor variant | right: val | right: test | safe: val | safe: test |
|---|---|---|---|---|
| single anchor | 0.513 | 0.555 | 0.455 | 0.512 |
| easy anchors (mean of 5) | 0.516 | 0.538 | 0.432 | 0.472 |
| easy minus hard anchors | 0.482 | 0.474 | 0.506 | 0.485 |
| single anchor, query prefix (chosen: right) | 0.520 | 0.556 | 0.437 | 0.490 |
| easy anchors (mean of 5), query prefix | 0.514 | 0.533 | 0.429 | 0.459 |
| easy minus hard anchors, query prefix (chosen: safe) | 0.462 | 0.467 | 0.519 | 0.497 |

Send-to-0.6B curve (target safe): the 0.6B's quality minus the balanced pick's on the flagged share (negative = a loss), test set.

| score | 5% | 10% | 15% | 20% | 25% | 30% | 40% | 50% | largest share with loss <= 0.01 (test) |
|---|---|---|---|---|---|---|---|---|---|
| probe (hidden state) | -0.025 | -0.017 | -0.030 | -0.052* | -0.064** | -0.077** | -0.095** | -0.109** | 10% |
| probe (final layer, last token) | -0.059 | -0.074** | -0.091** | -0.088** | -0.082** | -0.087** | -0.095** | -0.091** | 2% |
| bge-small embedding (logistic) | -0.051 | -0.056 | -0.092** | -0.091** | -0.097** | -0.126** | -0.132** | -0.134** | 2% |
| bge + hidden state | -0.039 | -0.032 | -0.037 | -0.037 | -0.050* | -0.085** | -0.093** | -0.117** | 0% |
| router's own estimate | +0.000 | +0.000 | -0.017 | -0.028 | -0.033 | -0.059** | -0.093** | -0.110** | 14% |
| zero-shot easy anchor | -0.156** | -0.140** | -0.187** | -0.186** | -0.192** | -0.192** | -0.174** | -0.187** | 0% |
| centroid: all-right minus none-right | -0.284** | -0.283** | -0.259** | -0.288** | -0.279** | -0.259** | -0.224** | -0.218** | 0% |
| 0.6B confidence (after answering) | -0.190** | -0.171** | -0.118** | -0.124** | -0.107** | -0.125** | -0.125** | -0.124** | 0% |

Deployable version: threshold chosen on cross-fitted training scores for loss <= 0.01, then applied to the test.

| score | train share | test share | newly moved off the balanced pick | quality change on flagged | quality change, all questions | seconds saved per flagged question | per question |
|---|---|---|---|---|---|---|---|
| probe (hidden state) | 2% | 2% | 1% | +0.042 [+0.000, +0.143] | +0.0006 [+0.000, +0.002] | 7.1 | 0.11 |
| probe (final layer, last token) | 0% | 0% | 0% | -0.500 [-1.000, +0.000] | -0.0006 [-0.002, +0.000] | 19.5 | 0.02 |
| bge-small embedding (logistic) | 0% | 0% | 0% | +0.500 [+0.000, +1.000] | +0.0013 [+0.000, +0.003] | 2.7 | 0.01 |
| bge + hidden state | 1% | 0% | 0% | -0.250 [-0.750, +0.000] | -0.0006 [-0.002, +0.000] | 23.1 | 0.06 |
| router's own estimate | 14% | 15% | 5% | -0.033 [-0.075, +0.008] | -0.0051 [-0.011, +0.001] | 1.9 | 0.29 |
| zero-shot easy anchor | 0% | 0% | 0% | +0.000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | 0.0 | 0.00 |
| centroid: all-right minus none-right | 0% | 0% | 0% | +0.000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | 12.4 | 0.03 |
| 0.6B confidence (after answering) | 1% | 1% | 1% | -0.308* [-0.600, -0.071] | -0.0025 [-0.005, -0.001] | 9.9 | 0.08 |

Item-response difficulty head and router + within-cluster difficulty (path AUC; gain vs the router alone):

| variant | path AUC | router | gain |
|---|---|---|---|
| head: embedding (shipped head) | 0.6055 | 0.6107 | -0.0051* [-0.010, -0.000] |
| head: hidden state (PCA 256) | 0.6058 | 0.6107 | -0.0049 [-0.010, +0.000] |
| head: embedding + hidden state | 0.6051 | 0.6107 | -0.0056* [-0.011, -0.001] |
| router + within-cluster probe (hidden state) | 0.6101 | 0.6107 | -0.0006 [-0.002, +0.001] |
| router + within-cluster bge-small embedding (logistic) | 0.6107 | 0.6107 | -0.0000 [-0.001, +0.001] |
| router + within-cluster bge + hidden state | 0.6101 | 0.6107 | -0.0006 [-0.002, +0.001] |

## never-used datasets (train 7426, test 3355)

0.6B right on 55% of test questions; at least as good as the balanced pick on 75%; balanced already picks the 0.6B for 0%.
Chosen: right -> last_16 (C=0.003), safe -> last_16 (C=0.03).

| score | AUROC right | within-dataset | AUROC safe | within-dataset | safe, where balanced picks another model | right vs bge | safe vs bge |
|---|---|---|---|---|---|---|---|
| probe (hidden state) | 0.711 | 0.606 | 0.522 | 0.543 | 0.521 | +0.096** [+0.078, +0.115] | -0.001 [-0.031, +0.027] |
| probe (final layer, last token) | 0.689 | 0.569 | 0.512 | 0.488 | 0.511 | +0.075** [+0.055, +0.093] | -0.011 [-0.040, +0.016] |
| bge-small embedding (logistic) | 0.614 | 0.502 | 0.523 | 0.522 | 0.523 | - | - |
| bge + hidden state | 0.705 | 0.579 | 0.519 | 0.533 | 0.519 | +0.090** [+0.075, +0.105] | -0.004 [-0.029, +0.017] |
| router's own estimate | 0.598 | 0.505 | 0.532 | 0.532 | 0.532 | -0.017 [-0.039, +0.004] | +0.009 [-0.028, +0.041] |
| zero-shot easy anchor | 0.448 | 0.481 | 0.504 | 0.502 | 0.503 | -0.166** [-0.195, -0.137] | -0.019 [-0.053, +0.010] |
| centroid: all-right minus none-right | 0.618 | 0.484 | 0.473 | 0.487 | 0.473 | +0.004 [-0.012, +0.019] | -0.050** [-0.083, -0.019] |
| 0.6B confidence (after answering) | 0.596 | 0.637 | 0.515 | 0.596 | 0.515 | -0.018 [-0.042, +0.008] | -0.007 [-0.042, +0.021] |

Zero-shot anchor variants (cosine of the bge-small embedding to anchor texts; no training): AUROC for the 0.6B right, inner validation / test; the starred variant was chosen on inner validation.

| anchor variant | right: val | right: test | safe: val | safe: test |
|---|---|---|---|---|
| single anchor | 0.507 | 0.423 | 0.460 | 0.510 |
| easy anchors (mean of 5) | 0.510 | 0.439 | 0.435 | 0.505 |
| easy minus hard anchors | 0.484 | 0.436 | 0.504 | 0.500 |
| single anchor, query prefix (chosen: right) | 0.515 | 0.448 | 0.439 | 0.506 |
| easy anchors (mean of 5), query prefix | 0.507 | 0.447 | 0.427 | 0.503 |
| easy minus hard anchors, query prefix (chosen: safe) | 0.468 | 0.430 | 0.511 | 0.504 |

Send-to-0.6B curve (target safe): the 0.6B's quality minus the balanced pick's on the flagged share (negative = a loss), test set.

| score | 5% | 10% | 15% | 20% | 25% | 30% | 40% | 50% | largest share with loss <= 0.01 (test) |
|---|---|---|---|---|---|---|---|---|---|
| probe (hidden state) | -0.149** | -0.140** | -0.149** | -0.170** | -0.174** | -0.183** | -0.194** | -0.199** | 0% |
| probe (final layer, last token) | -0.125** | -0.125** | -0.147** | -0.159** | -0.161** | -0.165** | -0.177** | -0.187** | 0% |
| bge-small embedding (logistic) | -0.143** | -0.158** | -0.147** | -0.156** | -0.156** | -0.168** | -0.174** | -0.167** | 0% |
| bge + hidden state | -0.155** | -0.185** | -0.171** | -0.164** | -0.161** | -0.172** | -0.180** | -0.193** | 0% |
| router's own estimate | -0.137** | -0.155** | -0.165** | -0.155** | -0.148** | -0.149** | -0.156** | -0.176** | 1% |
| zero-shot easy anchor | -0.202** | -0.193** | -0.193** | -0.183** | -0.184** | -0.185** | -0.172** | -0.182** | 0% |
| centroid: all-right minus none-right | -0.185** | -0.205** | -0.203** | -0.191** | -0.197** | -0.199** | -0.194** | -0.201** | 0% |
| 0.6B confidence (after answering) | -0.208** | -0.188** | -0.171** | -0.174** | -0.179** | -0.177** | -0.184** | -0.197** | 0% |

Deployable version: threshold chosen on cross-fitted training scores for loss <= 0.01, then applied to the test.

| score | train share | test share | newly moved off the balanced pick | quality change on flagged | quality change, all questions | seconds saved per flagged question | per question |
|---|---|---|---|---|---|---|---|
| probe (hidden state) | 0% | 0% | 0% | +0.000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | 0.0 | 0.00 |
| probe (final layer, last token) | 0% | 0% | 0% | +0.000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | 0.0 | 0.00 |
| bge-small embedding (logistic) | 0% | 0% | 0% | +0.000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | 0.0 | 0.00 |
| bge + hidden state | 0% | 0% | 0% | +0.000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | 0.0 | 0.00 |
| router's own estimate | 14% | 1% | 1% | -0.048 [-0.200, +0.111] | -0.0003 [-0.001, +0.001] | 4.3 | 0.03 |
| zero-shot easy anchor | 0% | 0% | 0% | +0.000 [+0.000, +0.000] | +0.0000 [+0.000, +0.000] | 0.0 | 0.00 |
| centroid: all-right minus none-right | 0% | 0% | 0% | -0.312* [-0.572, -0.077] | -0.0015 [-0.003, -0.000] | 6.9 | 0.03 |
| 0.6B confidence (after answering) | 0% | 0% | 0% | -0.333 [-1.000, +0.000] | -0.0003 [-0.001, +0.000] | 13.5 | 0.01 |

Item-response difficulty head and router + within-cluster difficulty (path AUC; gain vs the router alone):

| variant | path AUC | router | gain |
|---|---|---|---|
| head: embedding (shipped head) | 0.7667 | 0.7450 | +0.0217** [+0.017, +0.028] |
| head: hidden state (PCA 256) | 0.7656 | 0.7450 | +0.0206** [+0.016, +0.027] |
| head: embedding + hidden state | 0.7647 | 0.7450 | +0.0197** [+0.015, +0.026] |
| router + within-cluster probe (hidden state) | 0.7435 | 0.7450 | -0.0015 [-0.003, +0.000] |
| router + within-cluster bge-small embedding (logistic) | 0.7448 | 0.7450 | -0.0001 [-0.011, +0.000] |
| router + within-cluster bge + hidden state | 0.7448 | 0.7450 | -0.0002 [-0.003, +0.000] |

## Probes (model trained on waves 1-2)

| probe | P(0.6B right) | P(0.6B as good as balanced pick) |
|---|---|---|
| create a list in python with the numbers 1 to 5 | 0.71 | 0.97 |
| write a python function that adds two numbers | 0.52 | 0.96 |
| how do I reverse a string in python? | 0.65 | 0.97 |
| write a python function that returns the n-th Fibonacci number using memoization | 0.43 | 0.92 |
| write a function that finds the longest palindromic substring in O(n) time (Manacher's algorithm) | 0.30 | 0.94 |
| i love toast | 0.54 | 1.00 |
| What is the capital of Canada? | 0.72 | 0.90 |
| Prove that the square root of 2 is irrational. | 0.58 | 0.95 |
| A train leaves at 09:40 and arrives at 13:05. How long is the trip in minutes? | 0.64 | 0.91 |

## Yes/no self-assessment (zero-shot, one prefill, P(Yes) vs P(No); test questions only)

Full tables: reports/hidden_probe/yes_no_test.md (scripts/difficulty_models/yes_no.py --test-only, scripts/yes_no_eval.py; no near-duplicate filter there, so n is a little larger than above).

| signal | AUROC 0.6B right, fresh test | within-dataset | never-used | within-dataset |
|---|---|---|---|---|
| 0.6B P(IK) "can you answer this correctly?" | 0.532 [0.509, 0.556] | 0.515 | 0.371 [0.353, 0.387] | 0.542 |
| NLI zero-shot (deberta-v3-base-zeroshot-v2.0) | 0.536 [0.512, 0.558] | 0.498 | 0.551 [0.530, 0.569] | 0.518 |
| hidden-state probe P(right), same questions | 0.720 [0.699, 0.739] | 0.605 | 0.711 [0.694, 0.729] | 0.607 |

The 0.6B says Yes to almost everything: mean P(yes) 0.97, and 0.99-1.00 on Manacher and the Fibonacci probe. Only 41-64% of the next-token mass falls on Yes/No. On the never-used datasets its P(IK) is inversely related to being right. The NLI model gives a sensible ordering on the probes (Manacher 0.01, sqrt(2) proof 0.01, reverse a string 0.84), but its AUROC is 0.54-0.55. Neither carries useful signal; the 0.6B's activations do, but only through a trained probe.

## Not finished

- Yes/no variants 2 and 3 (0.6B "simple request?", 1.7B "could a 0.6B answer?") were still scoring on the GPU at report time. The first attempt ran out of memory on the 1.7B when another llama-server took 2 GB, and the 0.6B scores were lost; the rerun saves after each variant to data/external/difficulty/yes_no_test.jsonl. Rerun `python scripts/yes_no_eval.py` once it finishes.
- Yes/no signals as an extra feature next to the bge logistic, with the within-dataset gain bootstrapped: the code is in scripts/hidden_probe.py. It needs `yes_no.py` without `--test-only` (training questions too, about 15.5k prompts) and then a rerun of `hidden_probe.py`. Not run.
- Serve-prompt variant (the demo's generic system prompt instead of the dataset's): activations extracted (data/external/difficulty/hidden/qwen3-0.6b_serve.npz on 32.196.134.90), `hidden_probe.py --variant serve` not run.
- CPU cost per prompt at 8 threads (hidden-state prefill, 0.6B/1.7B yes/no, NLI): not measured cleanly. The box was at load average 18-22 from other jobs. hidden_cpu.log on the box is running under that contention.
- The activation files (760 MB each) stay on the spot box only; re-extraction takes about 15 minutes on an A10G (scripts/difficulty_models/qwen06_hidden.py).
