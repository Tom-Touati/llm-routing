# Standard metrics (development CV, first wave, out-of-fold)

Macro = mean over the 16 datasets (LLMRouterBench); best single = qwen3-4b, weak = qwen3-0.6b, strong = qwen3-4b (RouteLLM, generalised to a pool with latency as cost).

| router | AvgAcc (macro) | Gain@Best | Gain@Random | Gap@Oracle | CostSave vs best single | APGR | CPT(50%) | CPT(80%) | AIQ | path AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| no_routing | 0.654 | +0.1% | +24.4% | 18.6% | 0.4% | 0.663 | 0.26 | 0.60 | 0.5855 | 0.5818 |
| topic_trained | 0.657 | +0.4% | +24.6% | 18.5% | 3.4% | 0.718 | 0.19 | 0.54 | 0.5950 | 0.5936 |
| fine_topic | 0.665 | +1.3% | +25.8% | 17.6% | 8.9% | 0.731 | 0.20 | 0.51 | 0.5991 | 0.5977 |
| fine_resid_knn | 0.667 | +1.9% | +26.6% | 17.2% | 17.5% | 0.757 | 0.21 | 0.43 | 0.6050 | 0.6035 |
| qa_resid_aw1_nodens | 0.657 | +0.1% | +24.4% | 18.6% | 8.2% | 0.741 | 0.20 | 0.44 | 0.5984 | 0.5979 |
| oracle | 0.793 | +24.2% | +54.5% | 0.0% | 78.7% | 1.242 | 0.01 | 0.03 | 0.7728 | 0.7728 |

References: AvgAcc best single 0.654, random 0.533, oracle 0.793.

## Recall by how many models solve the question (at the best single model's latency)

| router | 0 solve | 1 solve | 2 solve | 3 solve | 4 solve | 5 solve |
|---|---|---|---|---|---|---|
| share of questions | 22.2% | 11.9% | 12.3% | 16.8% | 17.9% | 18.8% |
| best single | 0% | 36% | 69% | 86% | 96% | 100% |
| no_routing | 0% | 36% | 69% | 86% | 96% | 100% |
| topic_trained | 0% | 39% | 69% | 86% | 96% | 100% |
| fine_topic | 0% | 40% | 74% | 87% | 96% | 100% |
| fine_resid_knn | 0% | 41% | 73% | 87% | 97% | 100% |
| qa_resid_aw1_nodens | 0% | 40% | 70% | 85% | 96% | 100% |
| oracle | 0% | 100% | 100% | 100% | 100% | 100% |
