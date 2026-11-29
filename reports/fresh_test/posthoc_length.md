# Fresh test, POST-HOC: how much of the gain is answer-length prediction?

Not pre-registered. Run after reports/fresh_test/results.json was committed, prompted by the development finding in reports/headroom/ that topic routing predicts output length with a global per-arm median while the learned routers use a kNN length model. Same train/test/tuning as the pre-registered run.

Train 4865, fresh test 1584, B=2000. Gain in path AUC vs each rival, 95% CI.

| family | vs topic_trained (median lengths) | vs topic + kNN lengths | vs topic + ridge lengths |
|---|---|---|---|
| no_routing | +0.0003 [-0.0047, +0.0049] | -0.0023 [-0.0085, +0.0037] | -0.0057 [-0.0120, +0.0003] |
| topic_trained | +0.0000 [+0.0000, +0.0000] | -0.0025 [-0.0054, +0.0004] | -0.0060 [-0.0089, -0.0030] |
| topic_trained_knnlen | +0.0025 [-0.0004, +0.0054] | +0.0000 [+0.0000, +0.0000] | -0.0035 [-0.0054, -0.0014] |
| topic_trained_ridgelen | +0.0060 [+0.0030, +0.0089] | +0.0035 [+0.0014, +0.0054] | +0.0000 [+0.0000, +0.0000] |
| fine_topic | +0.0022 [-0.0022, +0.0065] | -0.0003 [-0.0050, +0.0042] | -0.0038 [-0.0085, +0.0011] |
| fine_resid_knn | +0.0030 [-0.0037, +0.0094] | +0.0005 [-0.0061, +0.0067] | -0.0030 [-0.0098, +0.0035] |
| fine_resid_knn_ridgelen | +0.0063 [-0.0004, +0.0128] | +0.0037 [-0.0027, +0.0103] | +0.0002 [-0.0062, +0.0063] |
| cluster | +0.0072 [+0.0029, +0.0113] | +0.0047 [+0.0013, +0.0080] | +0.0012 [-0.0027, +0.0051] |
| fine_resid_ridge | +0.0058 [+0.0009, +0.0104] | +0.0032 [-0.0009, +0.0072] | -0.0002 [-0.0047, +0.0043] |
