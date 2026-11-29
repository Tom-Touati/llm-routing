# Shipped router on the fresh test, mode by mode

1584 fresh-test questions (near-duplicates of training questions removed, as in reports/fresh_test) never used to build the artifact; packaged router vs packaged topic routing, same mode settings as the CLI. Quality = mean graded score (0-1); latency = predicted CPU seconds from the measured speed profile and the real answer length.

| mode | ours: quality / latency | topic routing: quality / latency | quality gain (95% CI) | same pick |
|---|---|---|---|---|
| fast | 0.460 / 6.3s, 91% within 11.8s | 0.430 / 6.5s, 85% within 11.8s | +0.030 [+0.013, +0.049] | 59% |
| balanced | 0.558 / 11.1s | 0.521 / 8.7s | +0.036 [+0.023, +0.051] | 66% |
| accurate | 0.658 / 25.4s | 0.653 / 25.1s | +0.005 [-0.002, +0.011] | 91% |

| always one model | quality | latency |
|---|---|---|
| qwen3-0.6b | 0.395 | 4.0s |
| qwen3-1.7b | 0.548 | 10.3s |
| qwen3-4b | 0.657 | 25.5s |
| qwen2.5-coder-1.5b | 0.487 | 10.0s |
| granite-4.2-3b | 0.582 | 36.5s |
