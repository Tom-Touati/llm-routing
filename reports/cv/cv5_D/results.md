# Cross-validated comparison (cv5_D; 5-fold, n=2886, quality auto_only)

| family | AUC | gain vs topic_trained | 95% CI | P(gain<=0) | gap to oracle recovered |
|---|---|---|---|---|---|
| oracle | 0.7728 | +0.1793 | [+0.1709, +0.1883] | 0.000 | 100.0% |
| fine_resid_knn | 0.6034 | +0.0099 | [+0.0047, +0.0146] | 0.000 | 5.5% |
| fine_resid_ridge | 0.6020 | +0.0084 | [+0.0040, +0.0124] | 0.000 | 4.7% |
| fine_topic | 0.5977 | +0.0041 | [+0.0011, +0.0070] | 0.007 | 2.3% |
| topic_trained | 0.5936 | +0.0000 | [+0.0000, +0.0000] | 1.000 | 0.0% |
| no_routing | 0.5818 | -0.0118 | [-0.0159, -0.0076] | 1.000 | -6.6% |

Per use case (AUC gain vs topic_trained, descriptive):

| use case | no_routing | fine_topic | fine_resid_ridge | fine_resid_knn |
|---|---|---|---|---|
| analyst | -0.0008 | +0.0000 | -0.0000 | +0.0052 |
| developer | -0.0072 | -0.0029 | -0.0022 | -0.0005 |
| drafting_rewriting | -0.0323 | -0.0013 | -0.0130 | -0.0184 |
| general_knowledge | +0.0009 | +0.0019 | -0.0023 | -0.0058 |
| knowledge_qa_context | +0.0096 | +0.0448 | +0.0580 | +0.0596 |
| tool_calling | +0.0092 | +0.0010 | -0.0036 | +0.0055 |
| triage_extraction | +0.0054 | -0.0011 | +0.0089 | +0.0207 |