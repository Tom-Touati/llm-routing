# Standard metrics on the held-out fresh test (1584 questions)

| router | path AUC (ours) | gain vs topic (95% CI) | AvgAcc (macro) | Gain@Best | Gap@Oracle | CostSave | APGR | CPT(50%) | CPT(80%) | AIQ | recall, 1-solver questions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no_routing | 0.6034 | +0.0003 [-0.0047, +0.0056] | 0.696 | +0.2% | 15.6% | 1.1% | 0.690 | 0.23 | 0.56 | 0.6053 | 42% |
| topic_trained | 0.6031 | +0.0000 [+0.0000, +0.0000] | 0.698 | +0.2% | 15.5% | 2.3% | 0.693 | 0.25 | 0.54 | 0.6048 | 43% |
| cluster | 0.6103 | +0.0072 [+0.0030, +0.0113] | 0.701 | +0.8% | 15.1% | 14.0% | 0.727 | 0.25 | 0.48 | 0.6114 | 40% |
| fine_resid_knn | 0.6062 | +0.0031 [-0.0032, +0.0104] | 0.691 | -0.8% | 16.7% | n/a | 0.709 | 0.24 | 0.49 | 0.6072 | 40% |
| oracle | 0.7779 |  | 0.815 | +20.4% | 0.0% | 79.2% | 1.238 | 0.01 | 0.03 | 0.7779 | 100% |

Best single model AvgAcc 0.696; questions only one model solves: 12.1%, best single model solves 42% of them.
