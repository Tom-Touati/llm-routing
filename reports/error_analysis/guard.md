# Output guard + escalation (fresh test, shipped router)

1584 fresh-test questions. A gold-free check flags broken answers; flagged questions are re-sent to a fallback model and the user waits for both. See scripts/guard_sim.py.

| mode | guard fires | false alarms | without guard | guard → next-best model | guard → Qwen3-4B | quality gain (→ next) |
|---|---|---|---|---|---|---|
| fast (all checks) | 8.3% | 31% | 0.460 · 6.3 s | 0.476 · 7.5 s | 0.491 · 9.5 s | +0.016 [+0.009, +0.025] |
| fast (strict: no repetition check) | 4.4% | 13% | 0.460 · 6.3 s | 0.470 · 6.8 s | 0.480 · 7.9 s | +0.010 [+0.004, +0.016] |
| balanced (all checks) | 7.3% | 49% | 0.558 · 11.1 s | 0.568 · 12.6 s | 0.575 · 14.1 s | +0.010 [+0.003, +0.018] |
| balanced (strict: no repetition check) | 2.9% | 20% | 0.558 · 11.1 s | 0.569 · 11.5 s | 0.570 · 12.2 s | +0.011 [+0.005, +0.017] |
| accurate (all checks) | 5.8% | 49% | 0.658 · 25.4 s | 0.665 · 27.7 s | 0.660 · 28.4 s | +0.008 [+0.002, +0.014] |
| accurate (strict: no repetition check) | 2.5% | 22% | 0.658 · 25.4 s | 0.665 · 26.3 s | 0.659 · 26.6 s | +0.008 [+0.003, +0.013] |

What the guard caught (balanced mode): repetition 69, no call 23, cut off 15, unknown function 7, invalid JSON 1
