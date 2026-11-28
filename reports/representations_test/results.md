# Representation comparison (test; same eval set and topic rival in every condition)

Prompts: train 2398, val 478, eval 479; quality auto+judge.

| representation | selected (val) | kNN | MF | MLP | logistic |
|---|---|---|---|---|---|
| hidden | knn | +0.0094 [-0.005, +0.023] |  |  |  |

Cells: AUC gain vs trained topic routing (95% bootstrap CI).