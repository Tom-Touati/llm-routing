# Very simple requests: where Qwen3-0.6B is enough

Free-form trivial requests ("create a list of 1-5 in python", "reverse a string", "what is 12*7?") were routed like benchmark questions, where code is graded by hidden unit tests and small models often fail, so they went to strong models. This round: a qwen3-8b judge wrote very simple requests and matched medium requests on the same topics and use cases, each with a short reference answer, plus more no-task messages; all five models answered with the demo's system prompt; the judge graded each answer against the reference (rubric levels in both orders, averaged, rescaled 0-1); a detector on the router's embedding flags very simple requests. Paired differences on the same requests, bootstrap 95% CIs; * p < 0.05, ** p < 0.01. Seconds: the reference CPU profile.

## Data

- 209 very simple and 124 medium requests over 8 use cases x 8 business themes, deduplicated, split 80/20 dev/test by a hash of the text; 4,000 ordinary benchmark questions as further negatives for the detector (half development, half test).
- 118 new no-task messages (deduplicated against the first round's 854), in data/no_task/messages_extra.jsonl; their graded replies in data/no_task/messages_extra_graded.jsonl.
- Judge consistency (rubric levels in both orders): exact agreement 66%, within one point 98% (n = 2,255).

## Qwen3-0.6B against Qwen3-4B and against today's choice

No fitting is involved here, so all graded requests count (development and test). "Today" is the shipped engine (artifacts/router through llm_router.serve.engine.RouterEngine) without the very-simple detector; gates loaded: stakes, no_task.

**Very simple requests**

- vs Qwen3-4B: 0.6B 0.703 vs 4B 0.773: **-0.071**** [-0.109, -0.034] (p = 0.001); seconds 1.8 vs 9.5 (-7.7** [-8.7, -7.0]); n = 209.
- vs today's balanced choice: 0.6B 0.703 vs balanced 0.768: **-0.065**** [-0.108, -0.024] (p = 0.003); seconds 1.8 vs 8.1 (-6.3** [-6.9, -5.8]); n = 209.
- vs today's fast choice: 0.6B 0.703 vs fast 0.718: **-0.016** [-0.056, +0.025] (p = 0.492); seconds 1.8 vs 6.7 (-5.0** [-5.6, -4.4]); n = 209.
- Today, balanced sends them to: qwen3-4b 68%, qwen3-1.7b 26%, qwen2.5-coder-1.5b 3%, qwen3-0.6b 2%; fast: qwen3-1.7b 84%, qwen2.5-coder-1.5b 8%, qwen3-0.6b 5%, qwen3-4b 4%.

**Medium requests (same topics)**

- vs Qwen3-4B: 0.6B 0.628 vs 4B 0.852: **-0.224**** [-0.278, -0.170] (p = 0.001); seconds 3.7 vs 13.1 (-9.5** [-10.4, -8.6]); n = 124.
- vs today's balanced choice: 0.6B 0.628 vs balanced 0.838: **-0.210**** [-0.268, -0.154] (p = 0.001); seconds 3.7 vs 12.8 (-9.1** [-9.9, -8.3]); n = 124.
- vs today's fast choice: 0.6B 0.628 vs fast 0.786: **-0.158**** [-0.222, -0.101] (p = 0.001); seconds 3.7 vs 12.1 (-8.5** [-9.5, -7.5]); n = 124.
- Today, balanced sends them to: qwen3-4b 67%, qwen3-1.7b 30%, qwen2.5-coder-1.5b 3%; fast: qwen3-1.7b 79%, qwen2.5-coder-1.5b 13%, qwen3-4b 8%.

**New no-task messages**

- vs Qwen3-4B: 0.6B 0.614 vs 4B 0.671: **-0.056** [-0.114, +0.004] (p = 0.064); seconds 1.5 vs 6.3 (-4.8** [-5.2, -4.6]); n = 118.
- vs today's balanced choice: 0.6B 0.614 vs balanced 0.602: **+0.013** [-0.002, +0.036] (p = 0.152); seconds 1.5 vs 2.3 (-0.8** [-1.3, -0.4]); n = 118.
- vs today's fast choice: 0.6B 0.614 vs fast 0.594: **+0.020** [-0.001, +0.049] (p = 0.086); seconds 1.5 vs 2.2 (-0.7** [-1.2, -0.4]); n = 118.
- Today, balanced sends them to: qwen3-0.6b 86%, qwen3-4b 11%, qwen3-1.7b 3%; fast: qwen3-0.6b 86%, qwen3-1.7b 9%, qwen3-4b 4%.

**Very simple requests by use case** (0.6B minus 4B, and 0.6B minus today's balanced choice)

| use case | n | 0.6B | 4B | 0.6B - 4B | 0.6B - balanced | seconds saved vs balanced |
|---|---|---|---|---|---|---|
| developer | 21 | 0.768 | 0.994 | -0.226** [-0.39, -0.08] | -0.226** [-0.39, -0.08] | 3.3 |
| knowledge_qa_context | 39 | 0.696 | 0.721 | -0.026 [-0.11, +0.05] | -0.010 [-0.09, +0.07] | 7.2 |
| summarization | 35 | 0.618 | 0.675 | -0.057 [-0.15, +0.05] | -0.086 [-0.17, +0.00] | 7.4 |
| triage_extraction | 18 | 0.618 | 0.660 | -0.042 [-0.13, +0.05] | -0.097 [-0.22, +0.02] | 6.3 |
| analyst | 28 | 0.987 | 0.955 | +0.031 [-0.03, +0.11] | +0.103 [+0.00, +0.21] | 5.5 |
| tool_calling | 20 | 0.562 | 0.725 | -0.163** [-0.25, -0.07] | -0.144** [-0.24, -0.06] | 7.3 |
| drafting_rewriting | 33 | 0.542 | 0.648 | -0.106 [-0.22, +0.01] | -0.102 [-0.23, +0.03] | 6.3 |
| general_knowledge | 15 | 0.942 | 0.967 | -0.025 [-0.07, +0.00] | -0.025 [-0.07, +0.00] | 5.6 |

## All five models (judge score 0-1 against the reference; seconds)

| model | very simple | seconds | medium | seconds | new no-task messages |
|---|---|---|---|---|---|
| qwen3-0.6b | 0.703 | 1.8 | 0.628 | 3.7 | 0.614 |
| qwen3-1.7b | 0.722 | 7.0 | 0.787 | 11.3 | 0.460 |
| qwen3-4b | 0.773 | 9.5 | 0.852 | 13.1 | 0.671 |
| qwen2.5-coder-1.5b | 0.737 | 4.5 | 0.756 | 14.2 | 0.585 |
| granite-4.2-3b | 0.653 | 10.5 | 0.732 | 20.1 | 0.622 |

## Policy (chosen on development requests)

For a flagged request, the cheapest model whose judged quality on very simple development requests of that use case is within 0.05 of the best model's: default **qwen2.5-coder-1.5b**; by use case: developer -> qwen3-1.7b, knowledge_qa_context -> qwen3-0.6b, summarization -> qwen2.5-coder-1.5b, triage_extraction -> qwen2.5-coder-1.5b, analyst -> qwen3-0.6b, tool_calling -> qwen2.5-coder-1.5b, drafting_rewriting -> qwen3-4b, general_knowledge -> qwen3-4b.

| use case | n (dev) | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen2.5-coder-1.5b | granite-4.2-3b |
|---|---|---|---|---|---|---|
| developer | 17 | 0.76 / 1.8s | 0.98 / 5.6s | 0.99 / 8.6s | 0.79 / 5.3s | 0.85 / 10.1s |
| knowledge_qa_context | 29 | 0.72 / 1.7s | 0.61 / 6.3s | 0.70 / 9.1s | 0.70 / 3.8s | 0.55 / 11.1s |
| summarization | 29 | 0.57 / 1.9s | 0.68 / 7.1s | 0.66 / 9.9s | 0.63 / 3.5s | 0.48 / 10.1s |
| triage_extraction | 15 | 0.62 / 1.5s | 0.75 / 6.5s | 0.66 / 9.1s | 0.71 / 4.8s | 0.47 / 11.2s |
| analyst | 20 | 0.98 / 1.7s | 0.91 / 7.3s | 0.94 / 12.6s | 0.96 / 4.7s | 0.98 / 8.2s |
| tool_calling | 17 | 0.59 / 2.0s | 0.63 / 9.9s | 0.76 / 10.5s | 0.75 / 6.6s | 0.60 / 14.4s |
| drafting_rewriting | 30 | 0.57 / 1.7s | 0.56 / 7.6s | 0.65 / 8.9s | 0.51 / 4.8s | 0.50 / 11.0s |
| general_knowledge | 10 | 0.91 / 1.8s | 0.81 / 6.3s | 0.95 / 7.5s | 0.91 / 3.3s | 1.00 / 9.0s |

## Detector

Logistic regression on the bge-small embedding plus the hand features, C = 10.0, chosen by 5-fold out-of-fold average precision on development data. **Requirement: at most 2% of matched medium requests and at most 1% of ordinary benchmark questions taken for very simple (5-fold out-of-fold scores on development data)**; threshold 0.917. Checked once on the held-out test split.

| held-out test | detector |
|---|---|
| AUROC (very simple vs the rest) | 0.998 (0.996 to 0.999) |
| very simple requests caught (n = 42) | **71.4%** (57.7% to 84.6%) |
| medium requests taken for simple (n = 17) | 0.0% (0.0% to 0.0%) |
| ordinary benchmark questions taken for simple (n = 2,000) | **0.4%** (0.1% to 0.6%) |

Recall by use case: analyst 88%, developer 50%, drafting_rewriting 100%, general_knowledge 40%, knowledge_qa_context 60%, summarization 83%, tool_calling 100%, triage_extraction 67%.

Checks: "create a list in python with the numbers 1 to 5" P = 1.00 (flagged); "how do I reverse a string in python?" P = 1.00 (flagged); "what is 12*7?" P = 1.00 (flagged); "write a function that finds the longest palindromic substring in O(n) time (Manacher's algorithm)" P = 0.07 (not flagged); "write a python function that adds two numbers" P = 0.99 (flagged); "What is the capital of Canada?" P = 1.00 (flagged).

## The policy against today's routing (held-out very simple requests)

As the engine can run it (use case = nearest development centroid; it matches the true use case on 48% of the held-out very simple requests):

- vs today's fast mode: policy 0.848 vs today 0.765: **+0.083*** [+0.009, +0.164] (p = 0.024); seconds 4.8 vs 5.9 (-1.1 [-2.9, +0.6]); n = 42.
- vs today's balanced mode: policy 0.848 vs today 0.789: **+0.060** [-0.009, +0.140] (p = 0.113); seconds 4.8 vs 7.2 (-2.3** [-3.9, -0.7]); n = 42.

With the true use case (an upper bound):

- vs today's fast mode: policy 0.818 vs today 0.765: **+0.054** [-0.018, +0.134] (p = 0.163); seconds 4.1 vs 5.9 (-1.8** [-3.3, -0.4]); n = 42.
- vs today's balanced mode: policy 0.818 vs today 0.789: **+0.030** [-0.042, +0.107] (p = 0.464); seconds 4.1 vs 7.2 (-3.1** [-4.3, -1.7]); n = 42.

One model for every flagged request (qwen2.5-coder-1.5b):

- vs today's fast mode: qwen2.5-coder-1.5b 0.833 vs today 0.765: **+0.068** [+0.000, +0.143] (p = 0.059); seconds 4.5 vs 5.9 (-1.4* [-3.0, -0.1]); n = 42.
- vs today's balanced mode: qwen2.5-coder-1.5b 0.833 vs today 0.789: **+0.045** [-0.018, +0.116] (p = 0.199); seconds 4.5 vs 7.2 (-2.7** [-4.1, -1.1]); n = 42.

Quality and seconds here cover only the flagged share of traffic; requests the detector misses keep today's routing.

## Wiring decision

Pre-stated gate: wire the detector in only if, on the held-out test split: (1) at most 1% of ordinary benchmark questions are flagged; (2) the rate on matched medium requests is not above 2% beyond chance (95% CI lower bound <= 2%, n being small); (3) the O(n) longest-palindrome probe is not flagged; (4) it catches at least half of the very simple requests; (5) the policy's judged quality on held-out very simple requests is at most 0.05 below today's balanced mode. Check 5 is applied to the policy as the engine runs it (predicted use case).

- benchmark_false_alarms_le_1pct: pass
- medium_false_alarms_ci_low_le_2pct: pass
- manacher_not_flagged: pass
- recall_ge_50pct: pass
- policy_quality_ge_balanced_minus_0.05: pass

**Passed: artifacts/router/simple.{pkl,json} written.**

## Limits

- The requests and references are written by a model; real simple requests are more varied, and the threshold should be rechecked on logged production traffic.
- The judge is qwen3-8b (the GPU share did not fit a larger one) and grades against its own reference answers; a judge this size can miss subtle errors, which flatters small models on medium requests more than on simple ones.
- The comparison uses judge-graded free-form answers, a different grading from the benchmark's unit tests.

## Wired (shipped state)

- Shipped: the main round's detector (threshold 0.917) and policy in artifacts/router/simple.{pkl,json}, applied in
  **fast and balanced only** (not accurate, deep, or when the high-consequence gate changed the mode), after the no-task
  gate and only when no small talk was detected (llm_router.system.SimpleRequestGate, serve/engine.py).
- Engine guard added at wiring: the gate overrides only when the policy's model is allowed in the mode and predicted no
  slower than the router's own choice for that question, so it can only make an answer cheaper.
- Seen when routing the probes: one- or two-word inputs ("toaster oven", "taverna") are flagged as very simple
  (P = 1.00; the training data had no such inputs), and the general-knowledge and drafting use cases map to Qwen3-4B
  (picked on 10 and 30 development requests). The guard keeps fast mode on its own faster choice for them.
- Pending: a top-up round with three more business themes (169 more requests, answered and graded) was still training
  at the deadline; `python scripts/simple_round.py train && python scripts/simple_round.py report` rebuilds the report and
  candidate in runs/simple/, and `report --wire` installs a candidate that passes the gate.
