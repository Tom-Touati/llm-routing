# Cross-validated comparison (loso_gated; 16-fold, n=2886, quality auto_only)

| family | AUC | gain vs topic_trained | 95% CI | P(gain<=0) | gap to oracle recovered |
|---|---|---|---|---|---|
| oracle | 0.7728 | +0.1939 | [+0.1847, +0.2022] | 0.000 | 100.0% |
| topic_trained | 0.5789 | +0.0000 | [+0.0000, +0.0000] | 1.000 | 0.0% |
| fine_topic | 0.5774 | -0.0014 | [-0.0034, +0.0008] | 0.863 | -0.7% |
| no_routing | 0.5773 | -0.0015 | [-0.0041, +0.0009] | 0.873 | -0.8% |
| fine_resid_knn_gated | 0.5722 | -0.0067 | [-0.0103, -0.0031] | 1.000 | -3.5% |
| fine_resid_knn | 0.5665 | -0.0124 | [-0.0170, -0.0076] | 1.000 | -6.4% |

Per use case (AUC gain vs topic_trained, descriptive):

| use case | no_routing | fine_topic | fine_resid_knn | fine_resid_knn_gated |
|---|---|---|---|---|
| analyst | -0.0017 | +0.0013 | -0.0163 | -0.0006 |
| developer | +0.0041 | +0.0013 | +0.0025 | +0.0036 |
| drafting_rewriting | -0.0518 | -0.0139 | -0.0340 | +0.0032 |
| general_knowledge | +0.0008 | +0.0026 | -0.0031 | +0.0003 |
| knowledge_qa_context | +0.0181 | +0.0041 | +0.0236 | +0.0236 |
| tool_calling | +0.0082 | -0.0041 | -0.0097 | -0.0004 |
| triage_extraction | +0.0254 | +0.0211 | -0.0115 | -0.0135 |