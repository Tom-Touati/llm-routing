# Cross-validated comparison (emb_BAAI_bge-large-en-v1_5; 5-fold, n=2886, quality auto_only)

| family | AUC | gain vs topic_trained | 95% CI | P(gain<=0) | gap to oracle recovered |
|---|---|---|---|---|---|
| oracle | 0.7728 | +0.1793 | [+0.1688, +0.1897] | 0.000 | 100.0% |
| fine_resid_knn | 0.6046 | +0.0110 | [+0.0055, +0.0167] | 0.000 | 6.1% |
| fine_resid_knn_ridgelen | 0.6043 | +0.0107 | [+0.0058, +0.0158] | 0.000 | 6.0% |
| knn | 0.6019 | +0.0083 | [+0.0032, +0.0134] | 0.000 | 4.6% |
| topic_trained_knnlen | 0.6014 | +0.0078 | [+0.0039, +0.0122] | 0.000 | 4.4% |
| fine_topic | 0.5977 | +0.0042 | [+0.0013, +0.0075] | 0.004 | 2.3% |
| topic_trained | 0.5936 | +0.0000 | [+0.0000, +0.0000] | 1.000 | 0.0% |
| no_routing | 0.5818 | -0.0118 | [-0.0156, -0.0072] | 1.000 | -6.6% |

Per use case (AUC gain vs topic_trained, descriptive):

| use case | no_routing | fine_topic | fine_resid_knn | knn | fine_resid_knn_ridgelen | topic_trained_knnlen |
|---|---|---|---|---|---|---|
| analyst | -0.0008 | +0.0000 | +0.0060 | -0.0007 | +0.0030 | +0.0006 |
| developer | -0.0072 | -0.0030 | -0.0018 | -0.0034 | -0.0035 | +0.0008 |
| drafting_rewriting | -0.0323 | -0.0013 | -0.0050 | -0.0053 | -0.0048 | -0.0035 |
| general_knowledge | +0.0009 | +0.0020 | -0.0064 | -0.0021 | -0.0126 | +0.0015 |
| knowledge_qa_context | +0.0096 | +0.0450 | +0.0555 | +0.0405 | +0.0523 | +0.0455 |
| tool_calling | +0.0092 | +0.0011 | +0.0025 | +0.0066 | +0.0049 | -0.0003 |
| triage_extraction | +0.0054 | -0.0011 | +0.0100 | +0.0021 | +0.0159 | -0.0200 |