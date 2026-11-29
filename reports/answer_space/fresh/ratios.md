# Routing ratios per mode (fresh test)

R1 = quality / heaviest model's; R2 = quality / cheapest satisfactory model's; R3 = latency / cheapest satisfactory model's (ratios of sums, 95% bootstrap CI).

| mode | R1 quality vs heaviest | R2 quality vs cheapest satisfactory | R3 latency vs cheapest satisfactory | latency vs heaviest | routed = target |
|---|---|---|---|---|---|
| economic | 0.827 [0.797, 0.854] | 0.689 [0.663, 0.714] | 1.235 [1.149, 1.329] | 0.423 [0.407, 0.440] | 19% |
| balanced | 0.969 [0.950, 0.989] | 0.807 [0.786, 0.829] | 2.237 [2.101, 2.381] | 0.766 [0.748, 0.784] | 10% |
| performance | 0.991 [0.977, 1.005] | 0.825 [0.805, 0.847] | 2.662 [2.505, 2.848] | 0.912 [0.898, 0.926] | 8% |

Heaviest model: qwen3-4b. No model satisfactory on 21% of questions. Cheapest satisfactory model: qwen3-0.6b 57%, qwen3-1.7b 11%, qwen3-4b 7%, qwen2.5-coder-1.5b 20%, granite-4.2-3b 5%.
