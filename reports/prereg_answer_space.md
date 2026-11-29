# Pre-registration: answer-space and density-aware router (second claim on the fresh test)

Written and committed before any second-wave label exists (runs/labels_more/ is empty when this
file is committed; compare `git log` for this file with the first label timestamp there). It sits
beside reports/prereg_fresh.md (the parallel session's claim) and shares its data, split, rivals
and statistic. Neither file changes the other's decision.

## Idea being tested
1. **Answer space.** Questions that need similar answers should share routing evidence, even when
   their wording differs. Each training question gets an answer text:
   - the dataset's own reference where one exists (SQL, answer spans, summaries, label names,
     extraction objects, function calls, numbers, the text of the correct option);
   - otherwise (MBPP, IFEval) a golden answer written by a heavy model (gpt-oss-20b). Golden code
     is kept only if it passes the MBPP tests, and golden IFEval answers only if they pass the
     IFEval checkers.
   A ridge map from question embedding to answer embedding (bge-small) is fitted on training
   questions only. Every question, training or test, is placed by its predicted answer embedding,
   so test questions never need an answer.
2. **Density as uncertainty.** For each question, features describe how crowded its neighbourhood
   of training questions is, in the question space and in the answer space:
   - top-1 and mean top-k similarity;
   - the number of neighbours above fixed similarity levels;
   - the spread of the neighbours' quality labels per model.
   Training questions get these features leaving themselves out.
3. **Model.** An MLP predicts each model's quality from:
   - the question embedding;
   - the predicted answer embedding;
   - the density features;
   - the topic classifier's probabilities.
   Routing uses the existing decision rule, plus a per-model uncertainty penalty that grows as
   the neighbourhood gets sparser.

## Candidate selection (fixed before any second-wave label is read)
- Family `qa_density_mlp`. Configurations: answer-space weight in {0, 0.5, 1}, density features
  on/off, uncertainty penalty in {0, 0.5, 1}, MLP width in {64, 256}.
- Selection uses development CV on first-wave prompts only (scripts/cv_lab.py folds: 5-fold,
  grouped by near-duplicate, same seed). The best configuration by CV AUC gain over
  topic_trained is frozen in reports/answer_space/frozen.json and committed. The fresh test is
  evaluated only after that commit.
- Development code reads first-wave labels only. Second-wave labels (`train` and `fresh_test`)
  are read only by the fresh-test run.
- Golden answers are generated for first-wave prompts and second-wave `train` prompts only.
  Nothing derived from a `fresh_test` prompt's reference or golden answer is used as a feature.

## Primary comparison
- Data, split, arms, graders, latency profile, near-duplicate filter, training set, tuning and
  metric: exactly as in reports/prereg_fresh.md (five main arms, path AUC on `fresh_test`,
  training on first wave + second-wave `train`).
- Candidate: the frozen `qa_density_mlp`. Rival: `topic_trained`.
- Statistic: stratified paired bootstrap of the AUC difference, B = 2000.
- Decision: "beats topic routing" if the 95% CI lies entirely above 0. Reported whatever the outcome.

## Key secondaries (same statistic, reported next to the primary)
1. Candidate vs `fine_topic` (topic routing at its strongest). "Beats topic routing at its strongest"
   only if this CI is also above 0.
2. Candidate vs `fine_resid_knn` (the parallel session's candidate). Descriptive.
3. Ablations of the frozen candidate: (a) no answer space, (b) no density features, (c) no
   uncertainty penalty. Each reports how much of the gain that ingredient carries.

## Does the router learn "sparse means use a stronger model"? (pre-declared secondary tests)
Density is the frozen candidate's mean top-10 question-space similarity to the training set.
Fresh-test prompts are split into terciles by it.
- **H1, the data.** The quality gap between qwen3-4b and qwen3-0.6b is larger in the sparsest
  tercile than in the densest. Reported as the difference of gaps with a bootstrap CI.
- **H2, the router.** At the balanced operating point, the share of questions sent to the large
  tier (qwen3-4b, granite-4.2-3b) is higher in the sparsest tercile than in the densest
  (bootstrap CI).
- **H3, the model.** Partial dependence: moving only the density features from the densest to
  the sparsest tercile's median raises the MLP's predicted qwen3-4b minus qwen3-0.6b gap
  (averaged over fresh-test prompts).
If H1 fails, the data does not support the premise, and H2/H3 are read as the router's prior,
not as learned truth.

## Exploratory, not part of the claim (reported descriptively on the fresh test and development CV)
- Modes `economic`, `balanced`, `performance`, each with its own latency weight, uncertainty
  penalty and sparse-question escalation threshold, fitted on validation.
- Few-shot retrieval: when the top neighbours pass a similarity threshold (fixed on development
  data), the three nearest training questions and their answers go into the prompt.
- Two extra arms of the same size class as existing ones: phi-4-mini (3.8B, vs qwen3-4b) and
  llama-3.2-1b (vs qwen3-0.6b). Seven-arm results are reported separately from the five-arm claim.
- Best-of-3 mode: the router's top three models answer, and a local judge (qwen3-4b) picks one.
  Its quality is compared with always-qwen3-4b, the router and the oracle of the same three,
  with latency counted as all three generations plus the judge.
- An agent review of fresh-test decisions flags patterns where the wrong model was chosen.

## Power (stated in advance)
The parallel session's estimate applies: about 2,000 fresh-test prompts, 95% CI half-width
about 0.005 AUC. A gain under about +0.005 will probably not be detected. A null result is
possible and will be reported.

## Amendment 1 (committed minutes after the file, before any second-wave label file exists)
Grid addition: MLP target in {direct quality, residual over the cross-fitted topic estimate (prediction = topic
estimate + MLP output, as in routers/residual.py)}. Reason: development CV already showed a direct MLP below topic
routing (-0.006) while topic-residual models were above it, so both are in the grid and the CV selection rule
above decides. Nothing else changes.

## Amendment 2 (2026-11-29, before this session has read any second-wave fresh_test label or result)
Development analysis (reports/headroom/) found that much of every learned router's gain over `topic_trained` comes
from its per-question answer-length predictor (kNN), while `topic_trained` predicts length with a global per-arm
median. Added key secondary 4: the frozen candidate vs `topic_trained_knnlen` (the same topic router given the kNN
length model the candidate uses), same statistic. It isolates the gain from quality prediction. The primary and its
decision rule are unchanged.
