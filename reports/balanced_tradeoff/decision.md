# Balanced mode: the shipped setting

**Current (final):** the per-second rule with the hallucination penalty, re-selected by leaving one dataset out (see the last section). The hybrid described next shipped briefly and was withdrawn.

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
- The realistic-conversations round (real first-turn messages, judge-graded) has not been folded in.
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

## Quality guard and the unseen-dataset loss: pre-declaration (written and committed before running)

The user's decision: add a guard, and find a setting that does not lose on unseen datasets. The never-used datasets
have now been looked at three times, so they cannot select anything; selection is by leave-one-dataset-out over the
waves 1-3 benchmark datasets, and the never-used datasets and the fresh test only confirm.

**Guard** (`ModeConfig.max_gap`, balanced: 0.10): never choose a model whose predicted quality is more than 0.10 below
the best allowed model's. It also binds the simple-request gate's override (the gate only overrides if its model passes
the guard; otherwise balanced's own choice stands). The no-task gate is exempt (its evidence is its own judged round; the
router's predicted quality for small talk is not meaningful). Fast mode is not guarded (it would conflict with its
time budget).

**Variants** (balanced; everything else as shipped):

- (a) the shipped hybrid (0.08 per doubling + 0.02 per reference second beyond 15 s) + guard;
- (b) as (a), but questions flagged unfamiliar by the novelty detector are decided by (c);
- (c) the old per-second rule (0.0173 per second) + guard;
- (d) the old per-second rule as it was (reference).

**Measurement:** leave one dataset out over the waves 1-3 benchmark datasets: train the shipped router family
(k = 64, s = 20) on the other datasets, route the held-out dataset; novelty flags from a local-density detector
(k = 5) fitted on the training datasets with the shipped rule (10% of familiar validation questions flagged).
Realised quality and reference-CPU seconds; paired differences against (d) pooled over all held-out datasets;
bootstrap stratified by dataset. Without the hallucination penalty and the unfamiliar-question fallback (the same
for every variant).

**Rule:** among the variants whose pooled quality is not significantly below (d) (two-sided p >= 0.05) and whose
one-sided 95% lower bound of the difference is above -0.005, pick the fastest by mean seconds. Confirm the pick once on
the never-used datasets and the fresh test: ship it only if neither shows a significant loss against (d); otherwise
ship (c).

## Result of the re-selection (shipped)

Round 1 (pre-declared, without the hallucination penalty; lodo.md) and round 2 (the same rule, with the penalty and two
variants from the decision-algorithm research; lodo2.md), leave one of 20 benchmark datasets out at a time, 24,879
questions; difference against (d), the per-second rule with the penalty:

| variant (round 2) | quality vs (d) | mean / p90 s | Qwen3-4B / 0.6B |
|---|---|---|---|
| (a) hybrid + guard | +0.083\*\* | 24.0 / 50.8 | 69% / 0% |
| (b) as (a), unfamiliar by (c) | +0.086\*\* | 24.0 / 50.8 | 72% / 0% |
| (c) per-second + guard | +0.087\*\* | 24.0 / 50.8 | 70% / 0% |
| **(d) per-second 0.0173, hallucination penalty 1** | 0.552 | 12.6 / 23.2 | 40% / 22% |
| (e) per-second, no penalty | −0.014\*\* | 11.5 / 20.7 | 34% / 23% |
| (f) 0.0186 per second, no penalty | −0.019\*\* | 11.1 / 20.1 | 32% / 24% |

Rule: the fastest variant not significantly below (d) with a one-sided bound above −0.005. (e) and (f) fail it; the
guarded variants pass but take twice as long; **(d) is picked and shipped** (router.json balanced back to the knee in
seconds; build.Recipe.balanced = None). Confirmations against (d): never-used datasets (e) +0.001, (f) −0.001,
guard +0.026\*\* at 17.7 vs 12.9 s; fresh test (e) −0.008\*, (f) −0.018\*\*, guard +0.063\*\* at 21 vs 11 s. Round 1
agrees (the guard +0.06 to +0.07\*\* at about 20 vs 11.5 s; pick (d)).

The guard: in balanced it turns the mode into "accurate"; it stays in the code, off. On the simple-request gate it was
tested as the user asked: under (d) "what's the capital of Canada?" still went to Qwen3-4B (balanced's own choice), so
per the rule agreed with the main session the gate ships without it and with a stricter detector threshold (0.985
instead of 0.917: held-out recall 75% → 60%, matched medium requests 3.3% → 0%, benchmark questions 0.35% → 0.1%). Under
that threshold "taverna", "toaster oven" and the SQL query are still flagged and go to the coder model; with the guard
instead they would stay on balanced's choice. Either is a simple.json change ("max_gap": 0.10 / "deployed_threshold").
