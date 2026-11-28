# Pre-registration: final test of the router against topic routing

Written before the test split was opened. Commit this file, then run
`scripts/run_experiments.py --stage test` (the script refuses to open the test split until this file is committed).

## Data and setup (frozen)
- Benchmark: data/benchmark.jsonl. Labelled subset: data/main_ids.txt (3,426 prompts, half of every source).
- Arms in the main comparison: qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen2.5-coder-1.5b, granite-4.2-3b (Q4_K_M GGUF, greedy decoding, 512 max new tokens, thinking off).
- Quality: auto-graders where available, and the gpt-oss-20b judge's correctness score (1-5, rescaled to 0-1) for the open-ended prompts (summaries, rewrites). Prompts missing a score for any arm are excluded.
- Latency: measured CPU profile in artifacts/cpu_profile.json (instance CPU, 3 threads, GPU hidden), applied to each arm's real prompt and output token counts.
- Embedder: BAAI/bge-small-en-v1.5 (fastembed).
- Split: deterministic hash split by (use case, source), seed 13, 70/15/15. Near-duplicates (cosine >= 0.95 to train) are removed from val/test.

## Routers in the test (frozen list)
- Basic: no_routing; rules_length; rules_keywords; topic_zeroshot; **topic_trained (the pre-registered rival)**; topic_gold (non-deployable upper bound for topic routing).
- Published, untuned: routellm_bert (RouteLLM's released classifier); topic_archrouter (Arch-Router-1.5B picks the topic).
- Ours (learned): knn (topic prior and topic fallback), cluster, topic_plus, mlp, mf.
- Dropped before test because they were clearly worse than the rival on dev (reported in reports/dev_*): logreg_emb, ensemble, knn_global_prior, ability_knn. ability_knn_mlp, skill_profile and the question-card routers are exploratory and reported separately, not part of the primary claim.
- Cascade (logprob escalation) is reported as a reference.

## Selection rule (decided now, applied automatically)
- "Ours" = the learned family with the highest validation AUC after each family's grid is tuned on validation. Every family gets the same tuning procedure; the selected config is refit on train+val.
- Dev (outer val as eval) for reference: cluster had the best val AUC (0.616), then knn (0.609), against topic_trained 0.607.

## Primary claim and test
- Metric: normalised area under the quality-latency path curve (AUC) on the locked test split, over latency budgets from the cheapest to the most expensive single arm. The path is computed over operating points fixed before seeing test labels; no hull is taken over test points.
- Primary comparison: ours minus topic_trained, stratified paired bootstrap, B = 1000.
- Success criterion: the 95% CI of the AUC difference lies above 0.
- Pre-stated expectation from dev: a small difference (about +0.005), so a non-significant result is likely at this sample size (~500 test prompts). The outcome is reported either way.

## Secondary (reported, Holm-corrected where tested)
1. Latency needed to match always-qwen3-4b quality: ours vs topic_trained.
2. Quality at matched latency (each single arm's mean latency) vs topic_trained, paired sign-flip permutation tests, Holm-corrected.
3. Mean AUC gain vs topic_trained over 5 split seeds (repeated splits).
4. Per use case: win/tie/loss verdicts (descriptive).
5. Modes: fast meets its latency budget for >= 90% of prompts; accurate has the highest correctness; balanced sits between them.
6. Controls: shuffled-label router (gain vs no routing should include 0); leave-one-use-case-out; learning curve.
7. Published routers vs topic_trained (descriptive).
