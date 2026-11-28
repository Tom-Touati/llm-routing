# Pre-declared exploratory test: model's-eye representation (secondary, not the primary claim)

Declared before any test-split result exists (written after reports/prereg.md, commit 77bca40, and before
the test stage has produced output). This is **exploratory/secondary**. The primary claim and its
selection rule are unchanged and live only in reports/prereg.md.

## Hypothesis (from dev)
On dev (reports/representations/results.md: 5 arms, auto-graded quality, formula latency prior, eval n=397),
a kNN router reading the question through Qwen3-0.6B's own hidden states beat trained topic routing:
AUC +0.0147, 95% CI [+0.003, +0.027]. The bge-small kNN reached +0.0059 [-0.007, +0.018]. The
representation was chosen among three on that dev split, so it needs an independent confirmation.

## Exactly one configuration
- Representation the learned router sees: Qwen3-0.6B (unsloth Q4_K_M GGUF, the pool model), mean-pooled
  last-layer hidden state of the raw question text (no chat template; text truncated at 6,000 chars),
  unit-normalised, centred on the TRAIN-split mean, re-normalised. Cache: data/cache/emb_server_qwen3-0.6b-hidden.npz.
- Router family: `knn` (prior = trained-topic estimate, OOD fallback to the topic estimate), with the same
  validation grid as the dev run (`default_specs(fast=True)`: k in {16, 32}, temperature in {0.03, 0.1},
  shrink in {2, 8, 32, 128}). Configuration chosen by validation AUC, refit on train+val (as in the primary).
- Rival and evaluation set: identical to the primary test run. Same split (seed 13), the near-duplicate
  filter and the topic classifiers use the bge-small question embedding (RouterData.emb_q), arms = the five
  main arms, quality = auto-graders + the pinned gpt-oss-20b judge, latency = measured profile
  artifacts/cpu_profile.json.
- Command (run once, on the research instance, by the session that owns the test run):
  `python scripts/repr_experiment.py --stage test --conditions hidden --quality-source auto+judge --B 1000 --families knn topic_gold`

## Metric and decision
- Test AUC difference vs topic_trained, stratified paired bootstrap (B = 1000).
- "Confirmed" if the 95% CI is entirely above 0. Reported as exploratory regardless of the outcome, in the
  same table as the primary result, including a null or negative result.

## Shipping condition (independent of the test result)
The demo may use this representation only if the CPU-vs-GPU check (scripts/validate_hidden_cpu.py) passes:
median centred cosine >= 0.98 and mean top-32 neighbour overlap >= 0.8. Otherwise the demo uses the
primary router.
