# Making LLM routers robust to new use cases: what the literature offers

A survey made for this project on 2026-11-30, checked against each paper's arXiv abstract or HTML, an ACL
Anthology page, or the official repo. Entries marked *unverified* were read only via an abstract or a
search-engine summary.

**Our starting point:**
- New questions from known datasets: +0.0072 over topic routing.
- A whole dataset never seen (leave one dataset out): −0.0071.
- A whole use case never seen: about −0.007.
- Detecting unseen-dataset questions from the embedding: kNN and Mahalanobis reach AUROC 0.65–0.71; a
  local-density kNN ratio reaches 0.77.

| Method (year) | Idea | What it claims for unseen tasks, and how measured | Fits us? | Link |
|---|---|---|---|---|
| Shnitzer et al. (2023) | kNN correctness predictor per model; the "S3" score models the predictor's reliability as a function of distance to the new task and falls back to the best-average model | Leave-one-task-out on 29 HELM datasets: predictor accuracy only 0.59 on held-out tasks; S3 0.694 vs best single 0.688; with true reliability 0.735, so estimating reliability is the bottleneck; a few new-task labels lift accuracy to about 0.65 | Yes | arXiv 2309.15789 |
| ProxRouter (2025) | Soft cluster weights, prior × exp(−distance/τ), instead of hard k-means assignment | Leave-task-out, K=32: normalised AUC on outlier tasks 70.7→74.9 and 63.4→66.2, inlier tasks flat | Yes: a few lines on top of k-means | arXiv 2510.09852 |
| UniRoute (2025) | Per-cluster error vectors; soft cluster map | Unseen *LLMs* only, prompts split at random; prompt shift left as future work | Not our problem | arXiv 2502.08773 |
| RouterDC (NeurIPS 2024) | 86M encoder, dual contrastive training | OOD +1.9 over the best single LLM, but the OOD sets are close siblings of training sets | Yes on CPU; weak evidence for new use cases | arXiv 2409.19886 |
| IRT-Router (ACL 2025) | Item response theory (ability × difficulty), kNN warm-up | 4 held-out datasets: 69.3 vs 67.4 reward; warm-up ablation tiny | Yes | arXiv 2506.01048 |
| GraphRouter (ICLR 2025) | Edge prediction on a task–query–LLM graph | Abstract: at least +9.5% on new-LLM and diverse-task settings (*protocol unverified*) | Maybe | arXiv 2410.03834 |
| ProbeDirichlet / RouterXBench (2026) | Probe on the small model's multi-layer hidden states | Train Alpaca/MMLU/Big-Math, test Magpie/MMLU-Pro/MATH: OOD AUROC 65.5 vs 55.2 for an embedding MLP; one seed, one small/large pair | Yes: one prefill of the small model | arXiv 2602.11877 |
| SparseNN online active learning (2026) | Label the queries where per-model performance is "sparse" (a specialist matters) | Near full-annotation routing with up to 73% fewer labels under topic shift | Yes | aclanthology.org/2026.findings-emnlp.2428 |
| Conformal LLM routing (2026) | Logistic gate with a Clopper-Pearson threshold | Violation rate kept below α on GSM8K and MMLU; no claim under distribution shift | Yes | aclanthology.org/2026.acl-srw.70 |
| Weighted conformal under covariate shift (2019) | Reweight calibration points by the test/train likelihood ratio | Coverage holds under covariate shift if the ratio is known or estimated | Yes | arXiv 1904.06019 |
| BaRP bandit router (2025) | Contextual bandit trained only on the chosen model's outcome | "Generalises robustly to unseen tasks" (*protocol unverified*) | Yes | arXiv 2510.07429 |
| Arch-Router (2025) | 1.5B model maps queries to written route descriptions; add routes without retraining | Conversational data only, no OOD claim | Tested here as a topic picker | arXiv 2506.16655 |
| Smoothie (2024) | Label-free: latent-variable model over all candidates' outputs | Best model on 9 of 14 tasks; needs every model's output | No: all five models must run | arXiv 2412.04692 |
| Deep kNN OOD (2022), SNGP (2020) | kNN-distance OOD detection; distance-aware GP output layer | General OOD methods, not tested on routing | Yes | arXiv 2204.06507, 2006.10108 |

**Benchmark findings:**
- **LLMRouterBench** (arXiv 2601.07206): routers cluster together, several don't beat the best single
  model, and the embedder choice is not significant (as our gap 11 found). Random splits only.
- **Routing Plateau** (arXiv 2606.07587): 21 methods plateau far below the oracle; routers mostly learn
  global averages rather than per-query signals.
- **"When Lightweight Routers Fail"** (NeurIPS 2026, *unverified*): routers degrade under held-out
  task-family shift; deterministic validity checks are the more dependable escalation signal.
- **DomainBed** (arXiv 2007.01434): tuned plain training beats specialised domain-generalisation
  methods; the model-selection protocol decides.

**Recommendations for this project, by expected value:**
1. Distance-aware shrinkage of the cluster estimate toward the topic table, driven by the local-density
   remoteness score (ProxRouter + S3), tuned by leave-one-dataset-out.
2. A hidden-state probe on Qwen3-0.6B as a routing feature (the only signal with published evidence of
   holding up out of distribution).
3. Select hyperparameters by leave-one-dataset-out, not random splits.
4. Active labelling of new use cases (sparsity score vs OOD score vs random), measuring gap recovery per
   25/50/100 labels.
5. A risk-controlled downgrade gate (Clopper-Pearson), checking whether the guarantee survives a held-out
   dataset.
