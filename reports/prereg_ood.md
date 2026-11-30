# Pre-registration: does routing transfer to datasets never seen in development? (out-of-distribution test)

Written and committed before any label of the reserve exists (runs/labels_ood/ is empty; data/reserve/USAGE.md has
no entry). Closes gap 5 of docs/gap_analysis.md. Independent of the other pre-registrations.

## Why
Development analysis found that learned routers win mostly on questions with near-template neighbours in training.
RouteLLM found routers near random outside their training distribution. This test measures transfer directly.

## Data
- Prompts: all 3,364 rows of data/reserve/reserve_ood.jsonl (sha256 in data/reserve/MANIFEST.json). Seven datasets
  never used in development, each graded by an existing grader:
  - multiple choice: OpenBookQA 500, CommonsenseQA 600, SciQ 600;
  - SVAMP 300 (arithmetic);
  - HumanEval 164 (code run against tests);
  - BoolQ 600 (yes/no over a passage);
  - CLINC150 600 (intent triage).
- Labels: the five main arms, identical generation settings, into runs/labels_ood/ (scripts/label_ood.sh).
- Quality auto-graded; latency from the measured CPU profile.

## Training set
- Included: every first-wave and second-wave labelled prompt, plus third-wave `train` prompts.
- Excluded: third-wave `fresh_test` (reserved for reports/prereg_scale.md).
- No reserve prompt is used for training or tuning. Tuning uses the same inner validation split of the training data
  as the other tests.

## Comparison (exactly one primary)
- Candidate `fine_resid_knn` vs rival `topic_trained`. The topic classifiers assign each new question to the nearest
  known use case or task type, as they would in production.
- Metric: path AUC on the 3,364 reserve prompts. Statistic: paired bootstrap stratified by dataset, B = 2000.
- Decision: "transfers" if the 95% CI is entirely above 0; "hurts" if entirely below 0; otherwise "no detectable
  difference". Reported whatever the outcome.

## Key secondaries (same statistic)
1. `fine_resid_knn` vs `topic_trained_knnlen` (same length model: the quality-only gain).
2. `fine_resid_knn_ridgelen` and `topic_trained_ridgelen` vs `topic_trained` (the length lever out of distribution).
3. Routing at all: `topic_trained` and `fine_resid_knn` vs `no_routing`, and the standard metrics
   (src/llm_router/eval/standard.py): Gain@Best, Gap@Oracle, CostSave, APGR, CPT.
4. Per dataset (descriptive), and the out-of-distribution guard: the share of reserve prompts it flags.
5. The three routing ratios (src/llm_router/eval/ratios.py) at the balanced operating point.

## Expected
Smaller gains than in distribution, possibly none. A null or negative result is informative, and will be reported.

## Amendment 1 (2026-11-30, about 04:05 UTC; the test has not been run and no analysis has read a reserve label)
The GPU box that held the third-wave labels was reclaimed (spot instance) at about 03:28 UTC, before this test ran;
those labels were never copied anywhere else. Independently of any result, the training set becomes every first-wave
and second-wave labelled prompt (no third-wave prompt). Everything else is unchanged: candidate `fine_resid_knn`,
rival `topic_trained`, metric, statistic, decision rule and secondaries. The run is `scripts/heldout_test.py ood
--no-wave3`.
