# Fresh held-out test (reports/prereg_fresh.md)

Train 4865 prompts (wave 1 + wave-2 train), fresh test 1584; quality auto_only; B=2000.

**Primary: fine_resid_knn vs topic_trained: +0.0030 AUC, 95% CI [-0.0037, +0.0094] -> not confirmed.**

Pre-declared secondaries (amendment 1):

- fine_resid_knn vs_fine_topic: +0.0008 [-0.0045, +0.0059]
- fine_resid_knn nn_sim_ge_0.91: +0.0168 [-0.0091, +0.0434] (n=302)
- fine_resid_knn nn_sim_lt_0.91: -0.0017 [-0.0081, +0.0046] (n=1282)

Same distribution as the first wave (same sources), new items: not a test of generalisation to new kinds of request.

| family | AUC | gain vs topic_trained | 95% CI |
|---|---|---|---|
| cluster | 0.6103 | +0.0072 | [+0.0029, +0.0113] |
| fine_resid_ridge | 0.6089 | +0.0058 | [+0.0010, +0.0104] |
| resid_ridge | 0.6075 | +0.0044 | [+0.0000, +0.0085] |
| resid_knn | 0.6069 | +0.0038 | [-0.0027, +0.0101] |
| fine_resid_knn (primary) | 0.6061 | +0.0030 | [-0.0037, +0.0094] |
| knn | 0.6055 | +0.0024 | [-0.0025, +0.0069] |
| fine_topic | 0.6053 | +0.0022 | [-0.0022, +0.0065] |
| no_routing | 0.6034 | +0.0003 | [-0.0047, +0.0049] |
| topic_trained | 0.6031 | +0.0000 | [+0.0000, +0.0000] |
| topic_gold | 0.6029 | -0.0002 | [-0.0019, +0.0013] |