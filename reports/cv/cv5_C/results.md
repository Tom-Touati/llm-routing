# Cross-validated comparison (cv5_C; 5-fold, n=2886, quality auto_only)

| family | AUC | gain vs topic_trained | 95% CI | P(gain<=0) | gap to oracle recovered |
|---|---|---|---|---|---|
| oracle | 0.7728 | +0.1793 | [+0.1709, +0.1883] | 0.000 | 100.0% |
| stack | 0.6001 | +0.0066 | [+0.0012, +0.0113] | 0.010 | 3.7% |
| resid_gbm | 0.5939 | +0.0004 | [-0.0060, +0.0061] | 0.467 | 0.2% |
| topic_trained | 0.5936 | +0.0000 | [+0.0000, +0.0000] | 1.000 | 0.0% |
| no_routing | 0.5818 | -0.0118 | [-0.0159, -0.0076] | 1.000 | -6.6% |

Per use case (AUC gain vs topic_trained, descriptive):

| use case | no_routing | resid_gbm | stack |
|---|---|---|---|
| analyst | -0.0008 | -0.0056 | +0.0024 |
| developer | -0.0072 | -0.0173 | +0.0061 |
| drafting_rewriting | -0.0323 | -0.0108 | -0.0166 |
| general_knowledge | +0.0009 | -0.0097 | -0.0024 |
| knowledge_qa_context | +0.0096 | +0.0515 | +0.0448 |
| tool_calling | +0.0092 | -0.0075 | +0.0018 |
| triage_extraction | +0.0054 | -0.0016 | -0.0128 |