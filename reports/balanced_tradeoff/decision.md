# Balanced mode: the shipped setting

**Shipped (the user's choice):** q − 0.08·log2(t / t_fastest) − 0.02·max(0, t − 15 s), t in reference-CPU seconds:
give up at most 0.08 quality per doubling of the wait against the fastest model, plus 0.02 per second of wait beyond
15 s. It replaces the knee in seconds (q − 0.0173·t). `build.Recipe.balanced`; `artifacts/router/router.json` edited in
place (modes.balanced, basic_modes.balanced, mode_usage_validation.balanced from the validation predictions); the
hallucination warning threshold was not recomputed.

**How it was chosen:** after looking at validation (results.md): 10 per-doubling, 8 per-second and 4 hybrid settings were
tried, and the hybrid rows were added after the first table. So the validation numbers flatter it; the held-out check
below is the honest one.

| | validation (n = 4,479) | never-used datasets, held out (n = 3,335) |
|---|---|---|
| quality vs the old rule | −0.007 (n.s.) | **−0.011\*\* [−0.017, −0.006]** |
| mean / p90 / geometric-mean seconds | 10.0 / 17.7 / 7.4 (old 10.4 / 18.5 / 7.9) | 9.9 / 17.6 / 6.6 (old 10.3 / 17.6 / 7.2) |
| Qwen3-4B / Qwen3-0.6B share | 16% / 22% (old 18% / 18%) | 24% / 1% (old 28% / 0%) |

Demo messages (T4 demo checkout, balanced): "how to python code a list" → coder (was 4B); "explain how transformers
use attention" → 1.7B (was 4B); "prove that sqrt 2 is irrational" → 0.6B (was 1.7B); "how much is 2+2" and "write a
SQL query for the 5 most recent orders" → 4B (were 1.7B); "toaster oven", "taverna", "what's the capital of Canada?"
stay on the 4B (their predicted quality gap, not the price of waiting); small talk goes to the 0.6B (no-task gate).

**Limits and open checks:**
- The price is on total time; the research (docs/tradeoff_calibration.md) suggests pricing the *perceived* wait
  (load, prefill, thinking, and generation slower than reading speed) and starting the absolute term at 20 s. Neither
  is built.
- The realistic-conversations round (real first-turn messages, judge-graded) is the deciding check; not in yet.
- The unfamiliar-question fallback's 4B ×1.15 weight (which keeps "summarise this: …" on the 4B) was not re-measured.
- Without the hallucination penalty in these tables (not stored with the predictions).
