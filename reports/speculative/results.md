# Speculative cascade: the smallest model's own confidence as the difficulty signal

Qwen3-0.6B answers first; an acceptor (its mean token log-probability, answer length and the router's prediction) decides whether to show its answer or the router's balanced choice. Path AUC over acceptance thresholds; paired bootstrap by use case or dataset; * p < 0.05, ** p < 0.01.

## fresh test (1,584 held-out questions)

- Qwen3-0.6B is right on 39% of them
- telling when it is right (AUROC): acceptor 0.682, its log-probability alone 0.670, the router's prediction alone 0.609
- its confidence vs the share of models solving the question: correlation +0.27
- path AUC: router 0.6095, speculative (parallel) 0.5373, cascade (sequential) 0.5264
- speculative (parallel) vs router: -0.0723** [-0.0850, -0.0605]
- cascade (sequential) vs router: -0.0831** [-0.0957, -0.0715]

| small answer accepted | quality | seconds | router at the same seconds | difference |
|---|---|---|---|---|
| 75% | 0.442 | 5.3 | 0.451 | -0.009 [-0.029, +0.012] |
| 50% | 0.479 | 6.4 | 0.478 | +0.001 [-0.020, +0.021] |
| 25% | 0.502 | 7.6 | 0.503 | -0.001 [-0.020, +0.017] |

- at balanced mode's quality (0.551 at 10.5 s): speculative 0.551 at 10.4 s, accepting the small answer on 0%, about 0.0 s of cancelled heavy work per question

## never-used datasets (3,355 held-out questions)

- Qwen3-0.6B is right on 55% of them
- telling when it is right (AUROC): acceptor 0.638, its log-probability alone 0.596, the router's prediction alone 0.612
- its confidence vs the share of models solving the question: correlation +0.25
- path AUC: router 0.7406, speculative (parallel) 0.7113, cascade (sequential) 0.7029
- speculative (parallel) vs router: -0.0294** [-0.0431, -0.0217]
- cascade (sequential) vs router: -0.0378** [-0.0513, -0.0302]

| small answer accepted | quality | seconds | router at the same seconds | difference |
|---|---|---|---|---|
| 75% | 0.589 | 3.3 | 0.627 | -0.039** [-0.054, -0.022] |
| 50% | 0.639 | 4.8 | 0.658 | -0.019** [-0.033, -0.004] |
| 25% | 0.687 | 6.8 | 0.697 | -0.010 [-0.021, +0.001] |

- at balanced mode's quality (0.731 at 8.7 s): speculative 0.731 at 8.7 s, accepting the small answer on 0%, about 0.0 s of cancelled heavy work per question

