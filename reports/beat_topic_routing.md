# Beating topic routing: development push after the pre-registered test

**Status: development evidence only.** Everything below is development cross-validation over all 2,886
first-wave auto-graded prompts, *including the original test items*. It chose the routers to confirm; it does not
confirm them. Confirmation is the fresh held-out test pre-registered in reports/prereg_fresh.md (commits f6e25cc,
7d4e34c, ffce95e), which needs a second labelling wave on the GPU. The original pre-registered result
(reports/test/: cluster +0.0018 AUC vs topic routing, CI [-0.0075, +0.0107]) remains the reported primary result.

## Method
- scripts/cv_lab.py: 5-fold cross-validation, stratified by use case and source, grouped so near-duplicates
  (cosine >= 0.95) never straddle folds. Inside each fold every family is tuned on an inner validation split and
  refit, exactly like the main protocol. Every prompt gets an out-of-fold prediction, so all 2,886 prompts are
  scored (the earlier dev split scored 397), which makes intervals about 2.7x narrower.
- Same metric as before: area under the latency-quality path, paired stratified bootstrap vs `topic_trained`.

## 1. Error analysis: where is there anything to win? (reports/cv/cv5_all/error_analysis.md)
| part of the quality matrix | share of variance |
|---|---|
| how hard the prompt is for every model (irrelevant to which model to pick) | 55% |
| which model is relatively better on this prompt | 45% |
| ...of which differs between datasets (what topic routing can learn) | 6% |
| ...of which varies within a dataset | 40% |

- No router predicts the within-dataset part yet: its out-of-fold R² is slightly negative for every family.
  Per-question difficulty is not readable from a sentence embedding with ~2,300 training questions.
- Where learned routers win: questions with a near-template neighbour in training (nearest-neighbour
  similarity >= 0.91: net +25 prompts for kNN, about 0 below 0.8), and context-grounded QA (knowledge_qa_context, +0.05 AUC).
- Where they lose: downgrading the 4B to the 1.7B (kNN 17 wins / 46 losses on that swap), and drafting/rewriting.
- The 8 topics are too coarse. Within "knowledge QA" SQuAD v2 (with unanswerable questions) and HotpotQA favour
  different models, and a classifier over the 20 task types already captures part of that.

## 2. Algorithms compared (development CV, n = 2,886; gain in AUC vs trained topic routing)
| family | idea | gain | 95% CI |
|---|---|---|---|
| **fine_resid_knn** | topic routing over 20 task types + shrunk residuals of nearest neighbours | **+0.0099** | [+0.0047, +0.0146] |
| fine_resid_knn_gated | same, corrections only when a neighbour is >= 0.85 similar | +0.0085 | [+0.0035, +0.0127] |
| fine_resid_ridge | 20-type topic estimate + ridge residual on [embedding, topic probs, features] | +0.0084 | [+0.0043, +0.0127] |
| resid_ridge | 8-topic estimate + ridge residual | +0.0069 | [+0.0031, +0.0105] |
| resid_knn | 8-topic estimate + neighbour residuals | +0.0066 | [+0.0020, +0.0113] |
| stack | non-negative per-model blend of topic, knn, cluster, resid_knn, resid_ridge | +0.0066 | [+0.0016, +0.0116] |
| cluster | k-means clusters shrunk to the topic table (the original pre-registered router) | +0.0063 | [+0.0022, +0.0111] |
| fine_topic | topic routing over 20 task types | +0.0041 | [+0.0011, +0.0070] |
| knn | kNN with topic prior | +0.0030 | [-0.0021, +0.0077] |
| topic_plus | topic probabilities + cheap features | +0.0028 | [-0.0021, +0.0080] |
| resid_mlp | 8-topic estimate + MLP residual (MLP on semantic embedding + topic probs) | +0.0024 | [-0.0021, +0.0076] |
| resid_gbm | 8-topic estimate + boosted-tree residual | +0.0004 | [-0.0054, +0.0064] |
| topic_gold | true topic (not deployable) | +0.0003 | [-0.0014, +0.0020] |
| mlp | MLP on the embedding alone | -0.0062 | [-0.0127, +0.0003] |
| averaged blends (3 tried) | e.g. fine_resid_knn + fine_resid_ridge | +0.0103 | [+0.0055, +0.0151] |

Takeaways:
- Working on the topic *residual* is what turns per-question models from losing (mlp -0.006, knn +0.003) into
  winning (+0.007 to +0.010). Topic routing is a strong, low-variance prior; the learned part should only correct it.
- An MLP or boosted trees on the residual overfit at this data size; ridge and shrunk neighbour averages do not.
- Ensembling adds nothing beyond the best single router (+0.0103 vs +0.0099).
- A bigger laptop embedder (bge-base) does not help (fine_resid_knn +0.0069 with bge-base vs +0.0099 with bge-small).

## 3. Does more data help? (reports/cv/learning_curve.png)
Gain vs topic routing at 25% / 50% / 100% of the training folds (~577 / 1,154 / 2,309 prompts):
resid_ridge 0.0000 / +0.0033 / +0.0069; cluster -0.0019 / +0.0043 / +0.0063; resid_knn -0.0094 / +0.0025 / +0.0066.
About **+0.0035 AUC per doubling** and not flattening yet. Extrapolated (an assumption, not a measurement):
~+0.012 at ~4,900 training prompts, ~+0.015 at ~10k. Topic routing itself barely improves with data (it has 8 numbers per model).

## 4. Where it breaks: unseen kinds of request (reports/cv/loso, loso_gated)
Leave-one-source-out (the router has never seen the held-out dataset):
fine_topic -0.0014, fine_resid_knn **-0.0124**, gated -0.0067, cluster -0.0071, knn -0.0136.
The learned gain is an *in-distribution* gain. For requests unlike anything in training, topic routing is the
safer choice; the similarity gate halves the damage but does not remove it. Production implication: route with the
learned router only when the request has close labelled neighbours, and keep collecting labels for new request types.

## 5. What would confirm it
reports/prereg_fresh.md: 4,000 new auto-graded prompts (data/benchmark_more.jsonl, built by scripts/build_more.py
from 21,453 available), a pre-declared 50/50 hash split into extra training and a fresh test, labelled with the
same five models (scripts/label_more.sh, about 2.1 GPU hours). Primary: fine_resid_knn vs topic_trained. Key secondary:
vs fine_topic (is it more than a finer taxonomy?), plus the near-template split. Run with
`python scripts/fresh_test.py --candidate fine_resid_knn --secondary fine_topic fine_resid_knn_gated fine_resid_ridge resid_ridge resid_knn cluster knn --B 2000`.

## 6. Result of the fresh held-out test (reports/fresh_test/, run exactly as pre-registered, commit 8c8e9c1)
Train 4,865 prompts (wave 1 + wave-2 train), fresh test 1,584 new prompts (437 near-duplicates of training dropped).

- **Primary: fine_resid_knn vs topic_trained +0.0030 AUC, 95% CI [-0.0037, +0.0094]: not confirmed.**
- Key secondary vs fine_topic: +0.0008 [-0.0045, +0.0059]. Near-template split: +0.0168 [-0.0091, +0.0434] on the
  302 questions with a >= 0.91-similar training neighbour, -0.0017 [-0.0081, +0.0046] on the other 1,282.
- The development CV gain (+0.0099) shrank to a third: the expected winner's curse after picking the best of 15
  families, plus fewer near-template questions in the fresh test once near-duplicates are removed.
- Descriptive (not the pre-registered comparison, several families): `cluster`, the router the demo ships,
  +0.0072 [+0.0029, +0.0113]; fine_resid_ridge +0.0058 [+0.0010, +0.0104]; resid_ridge +0.0044 [+0.0000, +0.0085].
  cluster was also +0.0063 in development CV, so it is the most consistent learned router, but this is not a confirmation.

### Post-hoc: the gain is answer-length prediction, not quality prediction (reports/fresh_test/posthoc_length.md)
Not pre-registered; prompted by the parallel session's development finding (reports/headroom/) that topic routing
predicts output length with one global median per model, while the learned routers predict it per question.
Giving topic routing a ridge length model (topic_trained_ridgelen) gains +0.0060 [+0.0030, +0.0089] over topic_trained
on the fresh test, about as much as any learned router. Against that length-matched rival every quality predictor is
indistinguishable from zero: cluster +0.0012 [-0.0027, +0.0051], fine_resid_ridge -0.0002, fine_resid_knn -0.0030.
**Conclusion: with ~5k labelled prompts, per-question quality prediction does not beat the topic table; the real
improvement over topic routing is predicting how long each model's answer will be (latency).**

### Learning curve on the fresh test (descriptive, B=200; reports/fresh_test/learning_curve.json)
Gain over topic_trained with 2,886 / 3,381 / 3,876 / 4,865 training prompts: cluster +0.0036 / +0.0026 / +0.0052 / +0.0072;
fine_resid_knn -0.0004 / -0.0009 / -0.0011 / +0.0030. Noisy; consistent with a slow rise, not with the development curve's
+0.0035 per doubling. The third labelling wave (reports/prereg_scale.md, run by the parallel session) tests this directly.

### Error patterns and sanity checks (reports/eval_framework/)
Both learned routers lose to topic routing in the same two places, replicating development CV: in balanced mode
when they downgrade the 4B to the 1.7B (cluster: -0.106 quality on those 188 questions, Holm p 0.017), and in fast mode
when they downgrade the 1.7B to the 0.6B (-0.167 on 115). Most such downgrades are harmless (163 of 188); a minority
fail completely. Plain-language patterns: reports/eval_framework/patterns.md. All sanity checks pass, including the
shuffled-label control (learned gain -0.0001 [-0.0048, +0.0049] with labels shuffled within use case).
