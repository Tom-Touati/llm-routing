# Balanced mode: the shipped setting

**Shipped (the user's choice):** q − 0.08·log2(t / t_fastest) − 0.02·max(0, t − 15 s), t in reference-CPU seconds:
give up at most 0.08 quality per doubling of the wait against the fastest model, plus 0.02 per second of wait beyond
15 s. It replaces the knee in seconds (q − 0.0173·t). `build.Recipe.balanced`; `artifacts/router/router.json` edited in
place (modes.balanced, basic_modes.balanced, mode_usage_validation.balanced from the validation predictions); the
hallucination warning threshold was not recomputed.

**How it was chosen:** after looking at validation (results.md): 10 per-doubling, 8 per-second and 4 hybrid settings were
tried, and the hybrid rows were added after the first table. So the validation numbers flatter it; the two held-out checks
below are the honest ones: level in distribution, a small loss on never-used datasets.

| | validation (n = 4,479) | fresh test, held out (n = 1,584) | never-used datasets, held out (n = 3,335) |
|---|---|---|---|
| quality vs the old rule | −0.007 (n.s.) | −0.004 (n.s.) [−0.016, +0.007] | **−0.011\*\* [−0.017, −0.006]** |
| mean / p90 / geometric-mean seconds | 10.0 / 17.7 / 7.4 (old 10.4 / 18.5 / 7.9) | 10.6 / 20.6 / 7.4 (old 10.7 / 21.0 / 8.0) | 9.9 / 17.6 / 6.6 (old 10.3 / 17.6 / 7.2) |
| Qwen3-4B / Qwen3-0.6B share | 16% / 22% (old 18% / 18%) | 23% / 20% (old 24% / 16%) | 24% / 1% (old 28% / 0%) |

Demo messages (T4 demo checkout, balanced): "how to python code a list" → coder (was 4B); "explain how transformers
use attention" → 1.7B (was 4B); "prove that sqrt 2 is irrational" → 0.6B (was 1.7B); "how much is 2+2" and "write a
SQL query for the 5 most recent orders" → 4B (were 1.7B); "toaster oven", "taverna", "what's the capital of Canada?"
stay on the 4B (the cluster router's predicted quality gap: none of them is flagged unfamiliar, so the fallback weight
below does not touch them); small talk goes to the 0.6B (no-task gate).

**Limits and open checks:**
- The price is on total time; the research (docs/tradeoff_calibration.md) suggests pricing the *perceived* wait
  (load, prefill, thinking, and generation slower than reading speed) and starting the absolute term at 20 s. Neither
  is built.
- The realistic-conversations round (real first-turn messages, judge-graded) is the deciding check; not in yet.
- Without the hallucination penalty in these tables (not stored with the predictions).

## Exploratory checks added after shipping

**Long-wait threshold at 20 s instead of 15 s** (post hoc, from docs/tradeoff_calibration.md): validation +0.019**
but +1.2 s mean and p90 22.2 s; held out the same quality as 15 s (−0.011**) at +1.2 s mean and p90 19.0 s. 15 s stays.

**Unfamiliar-question fallback weight** (Qwen3-4B counted ×1.0 / ×1.05 / ×1.15, shipped ×1.15), demo messages, balanced,
with the simple-request gate switched off so that only the fallback is measured:

| message | flagged unfamiliar | ×1.0 | ×1.05 | ×1.15 |
|---|---|---|---|---|
| summarise this: the meeting moved to Friday and Dana will send the agenda | yes | qwen3-1.7b | qwen3-4b | qwen3-4b |
| toaster oven, taverna, how much is 2+2, what's the capital of Canada?, SQL for the 5 most recent orders | no | qwen3-4b | qwen3-4b | qwen3-4b |
| how to python code a list | no | coder | coder | coder |
| explain how transformers use attention | no | qwen3-1.7b | qwen3-1.7b | qwen3-1.7b |
| prove that sqrt 2 is irrational | no | qwen3-0.6b | qwen3-0.6b | qwen3-0.6b |

Only the unfamiliar message moves. Re-measured under the new balanced rule on the never-used datasets (3,364 questions,
44% flagged unfamiliar; fallback_weight.md): ×1.0 is −0.006\*\* [−0.010, −0.002] for 0.7 s less, ×1.05 −0.001 (n.s.);
×1.15 stays.

**Interaction to check:** with the simple-request gate (wired in by another agent at 08:42 on the T4 demo checkout) on,
every demo message above except the proof went to qwen2.5-coder-1.5b, including "taverna" (P(very simple) = 100%;
the policy's own note: coder 0.51 vs 4B 0.65 on such requests) and "explain how transformers use attention".
