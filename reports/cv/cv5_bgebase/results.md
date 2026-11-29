# Cross-validated comparison (cv5_bgebase; 5-fold, n=2886, quality auto_only)

| family | AUC | gain vs topic_trained | 95% CI | P(gain<=0) | gap to oracle recovered |
|---|---|---|---|---|---|
| oracle | 0.7728 | +0.1793 | [+0.1709, +0.1883] | 0.000 | 100.0% |
| resid_knn | 0.6009 | +0.0074 | [+0.0022, +0.0122] | 0.003 | 4.1% |
| fine_resid_knn | 0.6004 | +0.0069 | [+0.0010, +0.0119] | 0.007 | 3.8% |
| cluster | 0.5980 | +0.0044 | [+0.0001, +0.0085] | 0.023 | 2.5% |
| knn | 0.5978 | +0.0042 | [-0.0014, +0.0094] | 0.063 | 2.4% |
| topic_trained | 0.5936 | +0.0000 | [+0.0000, +0.0000] | 1.000 | 0.0% |
| no_routing | 0.5818 | -0.0118 | [-0.0159, -0.0076] | 1.000 | -6.6% |

Per use case (AUC gain vs topic_trained, descriptive):

| use case | no_routing | fine_resid_knn | resid_knn | knn | cluster |
|---|---|---|---|---|---|
| analyst | -0.0008 | +0.0036 | +0.0019 | +0.0030 | +0.0018 |
| developer | -0.0072 | -0.0024 | -0.0009 | -0.0033 | -0.0083 |
| drafting_rewriting | -0.0323 | -0.0269 | -0.0239 | -0.0249 | -0.0261 |
| general_knowledge | +0.0009 | -0.0046 | -0.0086 | -0.0079 | -0.0026 |
| knowledge_qa_context | +0.0096 | +0.0531 | +0.0533 | +0.0471 | +0.0495 |
| tool_calling | +0.0092 | -0.0007 | +0.0027 | +0.0012 | +0.0021 |
| triage_extraction | +0.0054 | +0.0156 | +0.0138 | +0.0088 | +0.0031 |