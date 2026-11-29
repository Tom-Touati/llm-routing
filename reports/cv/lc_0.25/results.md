# Cross-validated comparison (lc_0.25; 5-fold, n=2886, quality auto_only)

| family | AUC | gain vs topic_trained | 95% CI | P(gain<=0) | gap to oracle recovered |
|---|---|---|---|---|---|
| oracle | 0.7728 | +0.1805 | [+0.1718, +0.1895] | 0.000 | 100.0% |
| fine_topic | 0.5948 | +0.0024 | [-0.0007, +0.0058] | 0.080 | 1.3% |
| fine_resid_ridge | 0.5934 | +0.0010 | [-0.0026, +0.0048] | 0.303 | 0.6% |
| resid_ridge | 0.5924 | +0.0000 | [-0.0037, +0.0037] | 0.513 | 0.0% |
| topic_trained | 0.5924 | +0.0000 | [+0.0000, +0.0000] | 1.000 | 0.0% |
| cluster | 0.5905 | -0.0019 | [-0.0065, +0.0030] | 0.803 | -1.1% |
| resid_knn | 0.5830 | -0.0094 | [-0.0147, -0.0040] | 1.000 | -5.2% |
| no_routing | 0.5827 | -0.0097 | [-0.0158, -0.0047] | 1.000 | -5.4% |

Per use case (AUC gain vs topic_trained, descriptive):

| use case | no_routing | cluster | resid_ridge | resid_knn | fine_topic | fine_resid_ridge |
|---|---|---|---|---|---|---|
| analyst | -0.0001 | -0.0020 | -0.0034 | -0.0064 | +0.0002 | +0.0009 |
| developer | -0.0022 | +0.0006 | -0.0044 | -0.0039 | +0.0060 | -0.0016 |
| drafting_rewriting | -0.0117 | -0.0240 | -0.0113 | -0.0130 | +0.0010 | -0.0154 |
| general_knowledge | -0.0010 | -0.0033 | -0.0062 | -0.0333 | +0.0016 | -0.0032 |
| knowledge_qa_context | -0.0242 | +0.0124 | +0.0154 | +0.0097 | +0.0168 | +0.0123 |
| tool_calling | +0.0144 | +0.0018 | +0.0031 | -0.0091 | +0.0030 | +0.0044 |
| triage_extraction | +0.0248 | -0.0015 | -0.0045 | -0.0018 | -0.0027 | -0.0057 |