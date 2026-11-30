# The shipped artifact on the in-distribution reserve (held-out test)

Pre-registered in reports/prereg_reserve_in.md. 2,000 reserve questions labelled, 1,071 after removing near-duplicates of the 24,879 training questions. Nothing refitted. Paired bootstrap stratified by source, B = 2000; * p < 0.05, ** p < 0.01.

**Primary (shipped system vs topic routing, path AUC): +0.0031 [-0.0026, +0.0092] (p = 0.329) -> no detectable difference.**

| system | path AUC |
|---|---|
| shipped system | 0.5808 |
| gate at 20% of familiar | 0.5814 |
| topic routing | 0.5777 |
| no routing | 0.5532 |
| oracle | 0.7594 |

- vs no routing: +0.0276** [+0.0176, +0.0377] (p = 0.000)
- unfamiliar-question gate at 20% of familiar instead of 10% (thresholds from leave-one-out remoteness of the training questions: 1.54 vs 2.11; shipped 1.99): +0.0006 [-0.0032, +0.0042] (p = 0.719)
- balanced mode as shipped: 0.545 right at 8.8 s vs topic routing 0.502 at 5.7 s; quality +0.043** [+0.024, +0.064], seconds +3.1** [+2.8, +3.5]
- flagged: unfamiliar-question gate 17.4%, high-stakes gate 3.0%
- balanced-mode model usage: qwen3-0.6b 20%, qwen3-1.7b 35%, qwen3-4b 38%, qwen2.5-coder-1.5b 4%, granite-4.2-3b 3%
