# Cross-validated comparison (lc_0.5; 5-fold, n=2886, quality auto_only)

| family | AUC | gain vs topic_trained | 95% CI | P(gain<=0) | gap to oracle recovered |
|---|---|---|---|---|---|
| oracle | 0.7728 | +0.1805 | [+0.1713, +0.1899] | 0.000 | 100.0% |
| cluster | 0.5967 | +0.0043 | [+0.0002, +0.0083] | 0.023 | 2.4% |
| fine_resid_ridge | 0.5957 | +0.0034 | [-0.0011, +0.0078] | 0.087 | 1.9% |
| resid_ridge | 0.5957 | +0.0033 | [-0.0000, +0.0072] | 0.033 | 1.8% |
| resid_knn | 0.5948 | +0.0025 | [-0.0027, +0.0071] | 0.163 | 1.4% |
| fine_topic | 0.5938 | +0.0014 | [-0.0018, +0.0046] | 0.233 | 0.8% |
| topic_trained | 0.5924 | +0.0000 | [+0.0000, +0.0000] | 1.000 | 0.0% |
| no_routing | 0.5814 | -0.0109 | [-0.0164, -0.0067] | 1.000 | -6.1% |

Per use case (AUC gain vs topic_trained, descriptive):

| use case | no_routing | cluster | resid_ridge | resid_knn | fine_topic | fine_resid_ridge |
|---|---|---|---|---|---|---|
| analyst | +0.0012 | +0.0018 | -0.0017 | +0.0006 | +0.0006 | +0.0021 |
| developer | -0.0087 | +0.0077 | +0.0057 | +0.0046 | -0.0037 | +0.0012 |
| drafting_rewriting | -0.0088 | -0.0198 | -0.0195 | -0.0208 | -0.0030 | -0.0157 |
| general_knowledge | +0.0005 | +0.0004 | -0.0007 | -0.0082 | +0.0010 | -0.0014 |
| knowledge_qa_context | -0.0113 | +0.0388 | +0.0359 | +0.0196 | +0.0234 | +0.0282 |
| tool_calling | +0.0134 | +0.0032 | -0.0027 | +0.0018 | +0.0011 | -0.0008 |
| triage_extraction | +0.0212 | -0.0101 | -0.0129 | +0.0058 | -0.0016 | -0.0145 |