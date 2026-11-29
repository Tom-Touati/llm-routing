# Question-card experiment (dev; rival = trained topic routing)

Prompts: train 1658, val 362, eval 397; embedder BAAI/bge-small-en-v1.5; quality auto_only; coverage all (card coverage tr 79%, va 80%, te 79%).

| condition | selected (val) | kNN vs rival | logistic vs rival | MLP vs rival |
|---|---|---|---|---|
| a_question_only | knn | +0.0075 [-0.003, +0.019] | -0.0344 [-0.058, -0.012] |  |
| b_oracle_card | knn | -0.0029 [-0.019, +0.014] | -0.0413 [-0.069, -0.019] |  |
| b_drop_train | knn | -0.0018 [-0.013, +0.012] | -0.0582 [-0.085, -0.036] |  |
| c_distilled_card | knn | +0.0081 [-0.002, +0.020] | -0.0409 [-0.062, -0.019] |  |
| c_drop_train | knn | +0.0054 [-0.007, +0.019] | -0.0198 [-0.041, +0.001] |  |