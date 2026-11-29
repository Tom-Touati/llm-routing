# Evaluation framework

One runner scores any router's per-question decisions the same way: the three routing ratios at the top, then
statistically flagged error patterns, then sanity checks. A strong agent (Claude subagents) judges answers blind for
the demo-like evaluation and writes the error patterns in plain words.

## Inputs and runner
- `decisions.jsonl`, one row per test question: `prompt_id, use_case, source, chosen{mode: arm}, pred_q{arm},
  true_q{arm}, latency_s{arm}`, optional `density, route_ms, judge_q{arm}`. Any router can produce it:
  - `scripts/make_decisions.py cv`: development-CV out-of-fold predictions (includes the original test items);
  - `scripts/fresh_decisions.py`: routers trained as in the pre-registered fresh test;
  - `scripts/demo_eval.py route`: the shipped demo router through `RouterEngine.route`;
  - the parallel session's `reports/answer_space/fresh/decisions.jsonl` (same format).
- `python scripts/eval_framework.py --decisions D --name N [--reference R] [--train-ids F] [--drop-near-dups]
  [--quality auto|judge] [--engine]` writes `reports/eval_framework/N/summary.md` (+ ratios.json, slices.csv,
  flagged.json, flagged_samples.jsonl, sanity.md/json).

## The two ratios kept in view (src/llm_router/eval/ratios.py, shared by both sessions)
- **R1 `quality_vs_heavy`**: routed quality / quality of always using the heaviest model (qwen3-4b).
- **R2 `quality_vs_target`**: routed quality / quality of the cheapest model that answers satisfactorily
  (score >= tau: 1 for pass/fail graders, 0.8 for graded scores; if none does, the cheapest best-scoring model).
- **R3 `latency_vs_target`**: routed latency / latency of that cheapest satisfactory model (1 = no wasted time).
Ratios of sums, 95% bootstrap CI stratified by use case, per mode, with always-one-model reference rows. Each question
is also classified as on target / overpaid (as good or better, slower) / underpowered (worse than the target).

## Error patterns
- **Paired vs a reference router** (`--reference`): per question, reference-minus-router quality and the mode's own
  utility (quality - lam x seconds); slice mean > 0 at Holm-corrected p < 0.05 is flagged. Slices: use case, source,
  density tercile (mean top-10 similarity to training), prompt-length tercile, chosen model, and *swap*
  (reference model -> router model).
- **Difficulty map**: slice-vs-rest of the router's own regret (vs oracle, vs target) and wasted latency. High on
  slices that are hard for every router; read it next to the paired table.
- **Plain-language patterns** (`patterns.md`): an agent reads the flagged slices' questions, every model's answer and
  the router's predictions, plus harmless-vs-harmful contrast cases, and writes what goes wrong and testable fixes.

## Sanity checks (pass/fail with a number)
train/test id and near-duplicate overlap; shuffled-label control (learned gain ~0 when labels are shuffled within use
case); oracle >= router >= worst arm; always-arm means reproduce the label files; mode ordering (latency and quality
fast <= balanced <= accurate); choice distribution not degenerate; calibration (ECE, reliability bins) and whether
within-question predicted differences carry signal; graders give 1.0 to the gold answer; CPU speed monotone in model
size; router overhead (machine-dependent budget); determinism, paraphrase flip rate per mode (agent-written
paraphrases, data/paraphrases_agent.jsonl); best-of-3 judge position bias (once runs/judge_best3 exists).

## Demo-like evaluation with the agent as judge (scripts/demo_eval.py)
`sample` (120 fresh-test questions stratified by source, + the agent-written interview set data/fresh_set_agent.jsonl
once its answers exist) -> `route` (shipped router and its basic topic router, every mode, via RouterEngine.route) ->
`pack` (every model's answer, shuffled, names hidden, rubric judge_instructions.md) -> Claude subagents grade ->
`merge` (unblind, judge_q, agreement with auto-graders: demo/agreement.md). Run the framework with `--quality judge`.

## Runs in this folder
| run | what | evidence |
|---|---|---|
| dev_cv__fine_resid_knn, dev_cv__cluster | development CV, vs topic_trained | development CV, includes the original test items |
| fresh__cluster, fresh__fine_resid_knn, fresh__topic_trained | fresh test (1,584), vs topic_trained | descriptive, after the pre-registered result |
| demo_shipped_auto, demo_shipped_judge | shipped demo router, 102 sampled fresh-test questions, auto vs agent-judge quality | descriptive |
| shuffled_control.json | shuffled-label control | development CV |
