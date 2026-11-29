# Routing ratios per mode (fresh test)

R1 = quality / heaviest model's; R2 = quality / cheapest satisfactory model's; R3 = latency / cheapest satisfactory model's (ratios of sums, 95% bootstrap CI).

| mode | R1 quality vs heaviest | R2 quality vs cheapest satisfactory | R3 latency vs cheapest satisfactory | latency vs heaviest | routed = target |
|---|---|---|---|---|---|
| fast | 0.700 [0.669, 0.733] | 0.583 [0.556, 0.609] | 0.725 [0.664, 0.790] | 0.248 [0.235, 0.264] | 39% |
| balanced | 0.849 [0.823, 0.876] | 0.708 [0.684, 0.732] | 1.271 [1.186, 1.370] | 0.435 [0.420, 0.453] | 19% |
| accurate | 1.001 [0.992, 1.010] | 0.834 [0.815, 0.858] | 2.905 [2.740, 3.082] | 0.995 [0.989, 1.004] | 7% |
| fast_topic | 0.654 [0.621, 0.687] | 0.545 [0.519, 0.572] | 0.746 [0.691, 0.804] | 0.256 [0.244, 0.268] | 39% |
| balanced_topic | 0.794 [0.765, 0.824] | 0.661 [0.637, 0.686] | 0.994 [0.932, 1.062] | 0.341 [0.331, 0.350] | 20% |
| accurate_topic | 0.994 [0.986, 1.002] | 0.828 [0.808, 0.851] | 2.876 [2.710, 3.060] | 0.985 [0.983, 0.988] | 8% |

Heaviest model: qwen3-4b. No model satisfactory on 21% of questions. Cheapest satisfactory model: qwen3-0.6b 57%, qwen3-1.7b 11%, qwen3-4b 7%, qwen2.5-coder-1.5b 20%, granite-4.2-3b 5%.
