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
