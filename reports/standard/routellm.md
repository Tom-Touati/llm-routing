# RouteLLM on its home ground: qwen3-0.6b (weak) vs qwen3-4b (strong)

Development 5-fold CV, n=2886; mean quality weak 0.384, strong 0.652; the strong model is needed (it alone is right) on 35.2% of prompts. Cost axis = share of calls to the strong model.

| router | APGR | CPT(50%) | CPT(80%) | APGR minus topic routing (95% CI) |
|---|---|---|---|---|
| random | 0.500 | 0.50 | 0.80 | |
| routellm_sw | 0.514 | 0.48 | 0.77 | -0.063 [-0.086, -0.040] |
| routellm_sw_g1e2 | 0.528 | 0.45 | 0.76 | -0.048 [-0.070, -0.027] |
| routellm_sw_g1e4 | 0.541 | 0.44 | 0.76 | -0.036 [-0.058, -0.015] |
| routellm_mf | 0.559 | 0.43 | 0.72 | -0.018 [-0.044, +0.007] |
| topic_trained | 0.577 | 0.42 | 0.69 | +0.000 [+0.000, +0.000] |
| fine_topic | 0.602 | 0.37 | 0.65 | +0.025 [+0.013, +0.038] |
| fine_resid_knn | 0.603 | 0.36 | 0.67 | +0.026 [+0.008, +0.044] |
| routellm_bert_released | 0.492 | 0.50 | 0.83 | -0.084 [-0.112, -0.056] |
| routellm_bert_retrained | 0.565 | 0.41 | 0.71 | -0.012 [-0.034, +0.008] |
