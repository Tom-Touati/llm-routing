# Representation comparison (dev; same eval set and topic rival in every condition)

Prompts: train 1658, val 362, eval 397; quality auto_only.

| representation | selected (val) | kNN | MF | MLP | logistic |
|---|---|---|---|---|---|
| q | knn | +0.0075 [-0.003, +0.019] | -0.0100 [-0.023, +0.003] | -0.0164 [-0.032, +0.003] | -0.0344 [-0.058, -0.012] |
| hidden | knn | +0.0119 [+0.000, +0.026] | +0.0069 [-0.008, +0.021] | -0.0225 [-0.039, -0.003] | -0.0665 [-0.087, -0.045] |
| concat | knn | +0.0075 [-0.006, +0.022] | -0.0011 [-0.019, +0.014] | -0.0181 [-0.040, +0.001] | -0.0618 [-0.087, -0.037] |

Cells: AUC gain vs trained topic routing (95% bootstrap CI).