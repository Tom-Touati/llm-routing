# Recognising questions from a never-seen dataset (leave one dataset out)

AUROC: 0.5 = no better than chance, 1 = perfect. 'Caught at p': share of the unseen dataset's questions flagged when the threshold is set (on validation) to flag p of familiar questions; in brackets the familiar share actually flagged on held-out questions.

| detector | AUROC (pooled) | AUROC (mean per dataset) | caught at 5% | caught at 10% | caught at 20% |
|---|---|---|---|---|---|
| knn1 | 0.707 | 0.683 | 7% (5%) | 18% (11%) | 40% (21%) |
| knn5 | 0.688 | 0.661 | 7% (5%) | 16% (10%) | 37% (21%) |
| local_knn5 | 0.771 | 0.766 | 22% (6%) | 38% (11%) | 60% (21%) |
| mahalanobis | 0.654 | 0.622 | 7% (5%) | 15% (10%) | 33% (21%) |
| class_mahalanobis | 0.655 | 0.625 | 7% (5%) | 15% (10%) | 34% (21%) |

| held-out dataset | knn1 | knn5 | local_knn5 | mahalanobis | class_mahalanobis |
|---|---|---|---|---|---|
| arc_challenge | 0.80 | 0.78 | 0.85 | 0.77 | 0.77 |
| banking77 | 0.76 | 0.76 | 0.63 | 0.67 | 0.68 |
| bfcl_v3_ast | 0.79 | 0.79 | 0.73 | 0.78 | 0.78 |
| finqa | 0.65 | 0.58 | 0.85 | 0.57 | 0.58 |
| gretel_text_to_sql | 0.64 | 0.57 | 0.80 | 0.48 | 0.48 |
| gsm8k | 0.85 | 0.84 | 0.85 | 0.79 | 0.80 |
| hotpotqa_distractor | 0.41 | 0.39 | 0.83 | 0.25 | 0.24 |
| ifeval | 0.77 | 0.74 | 0.90 | 0.68 | 0.69 |
| liquid_structured_extraction | 0.80 | 0.76 | 0.92 | 0.75 | 0.76 |
| mbpp | 0.75 | 0.76 | 0.58 | 0.82 | 0.82 |
| mmlu | 0.86 | 0.84 | 0.89 | 0.85 | 0.85 |
| squad_v1 | 0.25 | 0.21 | 0.49 | 0.13 | 0.13 |
| squad_v2 | 0.22 | 0.21 | 0.35 | 0.13 | 0.13 |
| triviaqa_nocontext | 0.99 | 0.99 | 0.94 | 0.98 | 0.98 |
| wikitablequestions | 0.61 | 0.57 | 0.91 | 0.57 | 0.57 |
| xlam_function_calling | 0.78 | 0.78 | 0.73 | 0.75 | 0.75 |
