# Cross-validated comparison (emb_mixedbread_ai_mxbai_embed_large_v1; 5-fold, n=2886, quality auto_only)

| family | AUC | gain vs topic_trained | 95% CI | P(gain<=0) | gap to oracle recovered |
|---|---|---|---|---|---|
| oracle | 0.7728 | +0.1793 | [+0.1688, +0.1897] | 0.000 | 100.0% |
| fine_resid_knn_ridgelen | 0.6058 | +0.0122 | [+0.0076, +0.0170] | 0.000 | 6.8% |
| fine_resid_knn | 0.6029 | +0.0093 | [+0.0041, +0.0146] | 0.000 | 5.2% |
| topic_trained_knnlen | 0.6004 | +0.0068 | [+0.0030, +0.0112] | 0.000 | 3.8% |
| knn | 0.5992 | +0.0056 | [+0.0010, +0.0105] | 0.006 | 3.1% |
| fine_topic | 0.5977 | +0.0041 | [+0.0013, +0.0075] | 0.004 | 2.3% |
| topic_trained | 0.5936 | +0.0000 | [+0.0000, +0.0000] | 1.000 | 0.0% |
| no_routing | 0.5818 | -0.0118 | [-0.0156, -0.0072] | 1.000 | -6.6% |

Per use case (AUC gain vs topic_trained, descriptive):

| use case | no_routing | fine_topic | fine_resid_knn | knn | fine_resid_knn_ridgelen | topic_trained_knnlen |
|---|---|---|---|---|---|---|
| analyst | -0.0008 | +0.0001 | +0.0042 | +0.0001 | +0.0042 | +0.0016 |
| developer | -0.0072 | -0.0029 | -0.0025 | +0.0005 | +0.0014 | +0.0035 |
| drafting_rewriting | -0.0323 | -0.0013 | -0.0104 | -0.0102 | -0.0057 | -0.0095 |
| general_knowledge | +0.0009 | +0.0020 | -0.0084 | -0.0038 | -0.0020 | -0.0010 |
| knowledge_qa_context | +0.0096 | +0.0448 | +0.0569 | +0.0367 | +0.0578 | +0.0450 |
| tool_calling | +0.0092 | +0.0011 | +0.0012 | +0.0041 | +0.0031 | -0.0002 |
| triage_extraction | +0.0054 | -0.0011 | +0.0126 | +0.0007 | +0.0146 | -0.0187 |