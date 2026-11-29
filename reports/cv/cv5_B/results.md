# Cross-validated comparison (cv5_B; 5-fold, n=2886, quality auto_only)

| family | AUC | gain vs topic_trained | 95% CI | P(gain<=0) | gap to oracle recovered |
|---|---|---|---|---|---|
| oracle | 0.7728 | +0.1793 | [+0.1709, +0.1883] | 0.000 | 100.0% |
| resid_ridge | 0.6004 | +0.0069 | [+0.0033, +0.0105] | 0.003 | 3.8% |
| resid_knn | 0.6001 | +0.0066 | [+0.0011, +0.0111] | 0.007 | 3.7% |
| resid_mlp | 0.5960 | +0.0024 | [-0.0030, +0.0072] | 0.150 | 1.4% |
| topic_trained | 0.5936 | +0.0000 | [+0.0000, +0.0000] | 1.000 | 0.0% |
| no_routing | 0.5818 | -0.0118 | [-0.0159, -0.0076] | 1.000 | -6.6% |

Per use case (AUC gain vs topic_trained, descriptive):

| use case | no_routing | resid_knn | resid_ridge | resid_mlp |
|---|---|---|---|---|
| analyst | -0.0008 | +0.0005 | +0.0016 | -0.0041 |
| developer | -0.0072 | +0.0073 | +0.0018 | -0.0095 |
| drafting_rewriting | -0.0323 | -0.0168 | -0.0126 | -0.0076 |
| general_knowledge | +0.0009 | -0.0070 | +0.0002 | -0.0065 |
| knowledge_qa_context | +0.0096 | +0.0436 | +0.0520 | +0.0419 |
| tool_calling | +0.0092 | +0.0013 | -0.0049 | -0.0033 |
| triage_extraction | +0.0054 | +0.0071 | -0.0108 | -0.0086 |