# Output guard + escalation (fresh test, shipped router)

1584 fresh-test questions. A gold-free check flags broken answers; flagged questions are re-sent to a fallback model and the user waits for both. See scripts/guard_sim.py.

| mode | guard fires | false alarms | without guard | guard → next-best model | guard → Qwen3-4B | quality gain (→ next) |
|---|---|---|---|---|---|---|
| fast (all checks) | 9.2% | 28% | 0.460 · 6.3 s | 0.478 · 7.6 s | 0.497 · 9.6 s | +0.018 [+0.010, +0.026] |
| fast (strict: no repetition check) | 4.4% | 13% | 0.460 · 6.3 s | 0.470 · 6.8 s | 0.480 · 7.9 s | +0.010 [+0.004, +0.016] |
| fast (strict + hallucination checks) | 5.2% | 11% | 0.460 · 6.3 s | 0.471 · 6.8 s | 0.486 · 8.1 s | +0.011 [+0.005, +0.017] |
| balanced (all checks) | 8.8% | 40% | 0.558 · 11.1 s | 0.573 · 12.8 s | 0.580 · 14.4 s | +0.015 [+0.007, +0.024] |
| balanced (strict: no repetition check) | 2.9% | 20% | 0.558 · 11.1 s | 0.569 · 11.5 s | 0.570 · 12.2 s | +0.011 [+0.005, +0.017] |
| balanced (strict + hallucination checks) | 4.4% | 13% | 0.558 · 11.1 s | 0.574 · 11.7 s | 0.575 · 12.5 s | +0.016 [+0.009, +0.023] |
| accurate (all checks) | 6.2% | 46% | 0.658 · 25.4 s | 0.666 · 27.8 s | 0.660 · 28.4 s | +0.008 [+0.003, +0.014] |
| accurate (strict: no repetition check) | 2.5% | 22% | 0.658 · 25.4 s | 0.665 · 26.3 s | 0.659 · 26.6 s | +0.008 [+0.003, +0.013] |
| accurate (strict + hallucination checks) | 2.9% | 20% | 0.658 · 25.4 s | 0.666 · 26.4 s | 0.659 · 26.7 s | +0.009 [+0.004, +0.014] |

What the strict + hallucination guard caught (balanced mode): no call 23, cut off 15, label not in list 12, invented schema 9, unknown function 7, unknown argument 3, invalid JSON 1
