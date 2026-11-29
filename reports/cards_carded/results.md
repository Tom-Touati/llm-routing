# Question-card experiment (dev; rival = trained topic routing)

Prompts: train 1308, val 290, eval 313; embedder BAAI/bge-small-en-v1.5; quality auto_only; coverage carded (card coverage tr 100%, va 100%, te 100%).

| condition | selected (val) | kNN vs rival | logistic vs rival | MLP vs rival |
|---|---|---|---|---|
| a_question_only | knn | -0.0012 [-0.012, +0.007] | -0.0448 [-0.073, -0.021] |  |
| b_oracle_card | knn | -0.0025 [-0.020, +0.015] | -0.0490 [-0.078, -0.023] |  |
| b_drop_train | knn | -0.0064 [-0.021, +0.009] | -0.0589 [-0.084, -0.033] |  |
| c_distilled_card | knn | +0.0050 [-0.003, +0.014] | -0.0455 [-0.068, -0.021] |  |
| c_drop_train | knn | -0.0016 [-0.012, +0.009] | -0.0354 [-0.061, -0.013] |  |