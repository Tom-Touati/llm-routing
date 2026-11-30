# Pre-registration: the shipped artifact on the locked in-distribution reserve

Written and committed before any reserve_in question is labelled, embedded or read (data/reserve/USAGE.md has no
reserve_in entry). Why: the shipped artifact is trained on every labelled question (24,879, waves 1-3, commit
254efae), and its own pre-registered held-out test (reports/prereg_scale.md, fresh test 3) was lost with the GPU box
that held the third-wave labels. This is its held-out test.

## Data
- 2,000 rows of data/reserve/reserve_in.jsonl: the first 2,000 by sha1(id + "|prereg_reserve_in"); the ids are in
  data/reserve/reserve_in_sample_ids.txt (committed with this file). Nine sources, about proportional.
- Labels: the five main arms, identical generation settings and graders (scripts/label_reserve_in.sh into
  runs/labels_reserve_in/). Rows with a missing label for any arm are dropped.
- Near-duplicates: rows whose bge-small cosine to any of the 24,879 training questions is >= 0.95 are dropped
  (same rule as every other test).
- Latency from the reference CPU profile (artifacts/cpu_profile.json), as in every test.

## Systems (all exactly as shipped in artifacts/router/; nothing is refitted)
- Candidate: the shipped RoutingSystem (cluster router + kNN answer lengths + hallucination penalty +
  unfamiliar-question gate at its shipped threshold + high-stakes gate), as llm_router.system scores it.
- Rival: topic routing as shipped (artifacts/router/basic.pkl).
- Reference: no routing (the single models, path over latency), and the oracle.

## Primary
Path AUC (mean quality over latency budgets between the fastest and the slowest single model) on the reserve rows,
candidate minus rival; paired bootstrap stratified by source, B = 2000. Decision: "beats topic routing" if the 95% CI
is entirely above 0; "worse" if entirely below; otherwise "no detectable difference". Reported whatever the outcome.

## Secondaries (same statistic, descriptive unless stated)
1. Candidate vs no routing.
2. Balanced mode as shipped (its lambda) vs topic routing's balanced mode as shipped: quality and seconds.
3. The unfamiliar-question gate at a 20%-of-familiar threshold instead of 10% (both thresholds estimated the same
   way: quantiles of the training questions' leave-one-out remoteness), vs the shipped threshold. This decides
   the "next change" found on the fresh test and the OOD set: adopt it only if its CI vs shipped is entirely above 0.
4. The share of reserve questions flagged by the unfamiliar-question gate and by the high-stakes gate.
5. Literature metrics (src/llm_router/eval/standard.py) for candidate and rival.
