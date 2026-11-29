# How much of the per-question signal is real? (label noise, gap 7)

600 first-wave questions, 5 models, 4 samples each at temperature 0.7, plus the greedy label.

- Samples disagree on 16% of (question, model) cells; the greedy label equals the samples' majority on 94%.
- Split-half reliability of the routing-relevant profile: r = 0.86 between two pairs of samples; 0.92 for four samples (Spearman-Brown). That is the share of per-question profile variance that repeats, the ceiling for any router's per-question knowledge.

| oracle on these questions | path AUC |
|---|---|
| on_greedy_labels | 0.7886 |
| on_one_sample | 0.7897 |
| on_success_rates (expected-success ceiling) | 0.7802 |
| best_single_on_rates | 0.5832 |

| router (out-of-fold) | scored on greedy labels | scored on success rates |
|---|---|---|
| no_routing | 0.5947 | 0.5901 |
| topic_trained | 0.6030 | 0.5992 |
| fine_topic | 0.6114 | 0.6070 |
| fine_resid_knn | 0.6160 | 0.6129 |
