# Pre-registration: does more training data let routing beat topic routing? (third labelling wave)

Written and committed before any third-wave label exists (labels land in runs/labels_wave3/; compare `git log`
for this file with the first label timestamp there). Independent of reports/prereg_fresh.md and
reports/prereg_answer_space.md, whose decisions it does not change.

## Why
The development learning curve gains about +0.0035 AUC over topic routing per doubling of training data, and
both second-wave tests train on about 5,000 prompts. This test asks whether roughly doubling the training data
again moves the gain clear of zero, on a larger and fully independent test set.

## Data
- Prompts: data/benchmark_more.jsonl rows 4,000 onwards, in file order (balanced round-robin across the 16
  auto-graded sources by construction). Ids in data/wave3_ids.txt.
- Split: the existing data/more_split.json (hash of the id, seed 31, 50/50 within source, committed before any
  second-wave label existed). Third-wave `train` rows are training data; third-wave `fresh_test` rows are the
  test ("fresh test 3"). Nothing is re-split.
- Labelling: the five main arms, identical settings and graders, in chunks of 2,000 prompts (every arm finishes
  a chunk before the next chunk starts). N = all chunks completed by every arm before 21:00 UTC on 2026-11-29.
  This rule does not depend on any result. If N < 4,000 the test is not run.
- Quality `auto_only`; latency from the measured CPU profile (artifacts/cpu_profile.json).

## Training set and filtering
Training = first wave + all second-wave prompts (train and fresh_test; both second-wave tests are reported before
this one is opened) + third-wave `train`. Fresh-test-3 prompts that are near-duplicates (bge-small cosine >= 0.95)
of any training prompt are dropped. Tuning: inner validation split of the training data (split_assign seed 14,
18%), refit on all training data (same code path as the earlier tests).

## Comparison (exactly one primary)
- Candidate: `fine_resid_knn` (fine-topic estimate + shrunk neighbour residuals; the best family in development
  CV, chosen before any second-wave label was read). Grid as in reports/prereg_fresh.md.
- Rival: `topic_trained`.
- Metric: path AUC on fresh test 3. Statistic: stratified (by use case) paired bootstrap, B = 2000.
- Decision: "beats topic routing" if the 95% CI lies entirely above 0. Reported whatever the outcome.

## Key secondaries (same statistic)
1. `fine_resid_knn` vs `fine_topic` (topic routing at its strongest).
2. The learning curve on fresh test 3: candidate minus `topic_trained` when trained on (a) the first wave only,
   (b) + second wave, (c) + third-wave train. Pre-declared expectation: the gain rises with training size.
3. The frozen answer-space candidate (reports/answer_space/frozen.json) vs `topic_trained`. Descriptive.
4. The three routing ratios (src/llm_router/eval/ratios.py): quality vs the heaviest model, quality vs the cheapest
   satisfactory model, latency vs the cheapest satisfactory model, at the balanced operating point.

## Power (stated in advance)
With N = 8,000 the test has about 4,000 prompts (95% CI half-width about 0.0035 AUC) and training has about
9,000 prompts. A gain under about +0.004 will probably not be detected.

## Amendment 1 (2026-11-29, third-wave labelling running; no third-wave label has been read)
Added key secondaries 5-6, same statistic:
5. `fine_resid_knn` vs `topic_trained_knnlen` (topic routing given the same kNN length model): the gain from quality
   prediction alone.
6. Length lever: `topic_trained_ridgelen` and `fine_resid_knn_ridgelen` (ridge length model, R2 about 0.6 on log
   tokens in development vs about 0.45 for kNN) vs `topic_trained`. Descriptive.
Primary unchanged.

## Amendment 2 (2026-11-29 ~18:40 UTC; no third-wave label has been read or copied off the labelling box)
The second GPU box, which was labelling the third wave, became unreachable at about 18:20 UTC before any label was
synced. The rule for N is replaced, independently of any result:
- If that box's disk is recovered, its labels are used, counting chunks completed by every arm before 21:00 UTC as before.
- Otherwise the third wave is relabelled from scratch, in the same chunk order with identical settings, on the first
  GPU that becomes free. N = the chunks completed by every arm before 06:00 UTC on 2026-11-30, minimum 4,000 as before.
Everything else is unchanged.
