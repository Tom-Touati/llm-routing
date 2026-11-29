# Skill-profile routing (dev, exploratory; rival = trained topic routing)

Prompts: train 1658, val 362, eval 397; quality auto_only; 79% of train questions have a decomposition.

| family | AUC | gain vs topic_trained | 95% CI |
|---|---|---|---|
| knn | 0.5684 | +0.0075 | [-0.003, +0.019] |
| skill_profile | 0.5682 | +0.0074 | [-0.007, +0.023] |
| topic_gold | 0.5620 | +0.0011 | [-0.006, +0.009] |
| topic_trained | 0.5608 | +0.0000 | [+0.000, +0.000] |
| no_routing | 0.5494 | -0.0114 | [-0.021, -0.002] |

## Which model is good at which kind of requirement (train success rate)

| requirement type | n | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen2.5-coder-1.5b | granite-4.2-3b |
|---|---|---|---|---|---|---|
| factual_recall | 136 | 0.32 | **0.55** | 0.54 | 0.39 | 0.49 |
| grounding | 51 | 0.38 | **0.51** | 0.46 | 0.43 | 0.44 |
| arithmetic | 185 | 0.54 | 0.71 | **0.81** | 0.55 | 0.72 |
| reasoning | 142 | 0.43 | 0.59 | **0.70** | 0.48 | 0.58 |
| code | 103 | 0.24 | 0.47 | **0.58** | 0.58 | 0.58 |
| tool_call | 176 | 0.43 | **0.53** | 0.53 | 0.47 | 0.45 |
| extraction | 317 | 0.42 | 0.56 | **0.61** | 0.48 | 0.61 |
| classification | 254 | 0.36 | 0.55 | **0.73** | 0.50 | 0.63 |
| format_constraint | 195 | 0.50 | 0.59 | **0.69** | 0.43 | 0.64 |
| style_edit | 48 | 0.62 | 0.76 | **0.85** | 0.50 | 0.68 |
| other | 28 | 0.71 | **0.76** | 0.76 | 0.32 | 0.73 |