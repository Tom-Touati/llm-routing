# Judge validation and agreement

## Against automatic graders

Prompts that have an automatic grader, so the judge's verdict can be checked against ground truth.

| judge | n | AUC (correctness vs auto pass) | Spearman | accuracy of correctness >= 3 |
|---|---|---|---|---|
| gpt-oss-20b | 525 | 0.77 | 0.56 | 76% |
| phi-4 | 210 | 0.79 | 0.49 | 74% |

## Between judge families

330 answers judged by both gpt-oss-20b and phi-4.

| dimension | Spearman | weighted kappa | within 1 point | mean gpt-oss-20b | mean phi-4 |
|---|---|---|---|---|---|
| correctness | 0.72 | 0.71 | 78% | 2.92 | 3.10 |
| completeness | 0.69 | 0.68 | 76% | 2.84 | 2.96 |
| concision | 0.57 | 0.34 | 89% | 4.40 | 4.79 |
