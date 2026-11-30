# Gap analysis against the routing literature

Reference papers (read directly for this note, 2026-11-29):
- **LLMRouterBench** (Li et al., arXiv:2601.07206, Jan 2026): the most comprehensive unified router evaluation so far.
  - Scale: 400K+ instances, 21 datasets, 33 models, about 10 baselines.
  - Splits: 70/30 train/test, repeated over 5 seeds.
- **RouteLLM** (Ong et al., ICLR 2025): two-model routing; the source of PGR, APGR and CPT; tests transfer to new
  model pairs and out-of-domain benchmarks.

## Where we already go further than both papers
| Practice | LLMRouterBench | RouteLLM | Us |
|---|---|---|---|
| Confidence intervals / significance | none (means over 5 seeds, no SD) | CIs for the random baseline only | stratified paired bootstrap, permutation tests, Holm correction |
| Pre-registered, locked test | no | no | yes (3 pre-registrations; fresh tests; locked reserve) |
| Baselines tuned as hard as the method | mostly official configs, no search | not stated | every family tuned on the same validation split |
| Leakage controls | not described | 0.95-similarity removal of eval items | near-duplicate groups across folds, shuffled-label control |
| Latency | estimated from tokens + provider throughput | call share only | measured CPU profile x predicted length; end-to-end replay |
| Judge validation | judges used, not validated | no agreement figures | judge vs auto graders, two judge families, blind Claude audit |
| Decomposing the gain | no | no | quality vs answer-length lever (reports/headroom/) |

## Gaps (what they do that we don't, or that neither does but we should)
Ordered by how much each would change a reader's conclusion and how cheap it is to close.

1. **Literature-standard metrics are missing, so our numbers can't be compared with published work.** We report path
   AUC and gain over topic routing. Readers expect:
   - **Gain@BestSingle and Gap@Oracle**, averaged per dataset (LLMRouterBench).
   - **CostSave:** the cost reduction at the best single model's accuracy (LLMRouterBench).
   - **APGR and CPT(50%/80%)** against the largest arm (RouteLLM).
   - A **random router at matched cost, with a CI** (RouteLLM). We have "no routing" (the arm mean) but no matched-cost random mix.

   All of this can be computed offline from existing out-of-fold and fresh-test predictions. *Cheap.*
2. **Recall on the questions where only a few models succeed.** LLMRouterBench attributes the oracle gap to "model-recall
   failures": on questions where at most three models are right, the best routers score about 24%. We never stratify by
   *how many models got it right* (0-5). This shows directly whether we lose on the questions that only the 0.6B or
   only Granite solve. *Cheap.*
3. **Pool composition and curation.** LLMRouterBench shows diminishing returns with pool size, and top-k curated pools
   beating random subsets. We only removed one arm at a time.
   - Our pool is small and largely nested: three Qwen3 sizes plus Coder and Granite.
   - With Phi-4-mini and Llama-3.2-1B arriving, run a subset study: oracle and router AUC for every subset of the
     7 arms. Report which pool maximises routing value, not just model quality. *Cheap once the new labels land.*
4. **Onboarding a new model.** RouteLLM reuses routers on new model pairs without retraining. Our per-arm predictors
   need labels for a new arm.
   - The missing curve: router quality when a new arm has n = 0, 50, 200, 1,000 labelled prompts. It was in the
     original trade-off map and was never run.
   - Phi-4-mini and Llama are the natural test. *Moderate.*
5. **Out-of-distribution evaluation.** RouteLLM's routers trained on one source were near random on others until
   in-domain labels were added.
   - We have leave-one-source-out CV (the fork) and now a locked reserve of 7 never-used datasets, not yet used.
   - The fork's finding that wins come from near-template neighbours makes this the most important open validity
     question. *Needs labels on the reserve: GPU.*
6. **Training-data augmentation.** RouteLLM's biggest gains came from extra judge-labelled and gold-labelled data:
   APGR on MT-Bench went from 0.58 to 0.80 for matrix factorisation. Our version is more labels (wave 3, running)
   and cleaner labels (multiple samples per question, not started).
7. **Label noise and the oracle's ceiling.** Neither paper measures it: both use one generation per query.
   - LLMRouterBench samples at temperature 0.2; we use temperature 0.
   - Neither paper's oracle can separate luck from skill, and nor can ours.
   - A multi-sample subset would let us report an achievable ceiling. That's a contribution beyond the literature,
     not just a catch-up. *GPU.*
8. **Contamination by pre-training.** Every source we use is a public benchmark, which small models may have seen in
   pre-training. RouteLLM checks overlap between its own training and test data, not memorisation.
   - This affects absolute accuracies and possibly which model looks best.
   - Partial mitigation: the agent-written interview set (64 questions) and the never-used datasets in the reserve.
     Neither is guaranteed unseen.
   - *Report as a limitation; optionally compare model ranks on the agent-written set with ranks on public sets.*
9. **Traffic mix.** LLMRouterBench macro-averages over datasets. We micro-average over prompts, so the mix of sources we
   happened to sample sets the weights.
   - A company's real traffic mix differs. Neither choice is "right".
   - Report both, plus a sensitivity check that reweights use cases, e.g. developer-heavy vs support-heavy traffic.
     *Cheap.*
10. **Calibration of predicted probabilities.** The cost trade-off assumes a predicted 0.7 means right 70% of the time.
    Neither paper checks this; we haven't yet either (it's on the fork's sanity list). *Cheap.*
11. **Embedding backbone.** LLMRouterBench finds little effect (about 2 points between encoders, no test). Ours is
    running on box B (bge-large, mxbai-large), with a bootstrap CI, which is more than they report.
12. **Scale of the comparison.** They evaluate about 10 published routers. We cover the same families:
    - kNN, MLP and matrix factorisation (EmbedLLM-like);
    - k-means cluster routing, which is what their top router, Avengers, does with k = 64;
    - RouteLLM's released BERT, and Arch-Router.

    Their headline also holds for us: most learned routers converge and few beat simple baselines. That's
    corroboration, not a gap. Say so in the write-up.

## What their findings predict for us
- "Many routing methods exhibit similar performance": matches our CV, where 15 families sit within about ±0.01.
- Top routers gain "up to 4%" accuracy over the best single model in a large, diverse pool. Our pool is small and
  nested, so expect less. Our real gain is latency at matched quality, which is what our modes and the length lever
  target.
- The large oracle gap comes from questions few models solve (gap 2) and is partly label noise (gap 7).

## Status (updated as gaps close)
| gap | status | evidence |
|---|---|---|
| 1 standard metrics | closed (dev); applied to each fresh test as it runs | src/llm_router/eval/standard.py, reports/standard/dev.md |
| 2 recall by number of models solving | closed (dev) | reports/standard/dev.md |
| 3 pool composition | closed (dev): diminishing returns (best pool AUC by size 0.588 / 0.599 / 0.607 / 0.611 / 0.616 / 0.615 for 2-7 models); phi-4-mini is the useful addition (+0.007), llama-3.2-1b adds nothing | reports/standard/pool_subsets.md |
| 4 onboarding a new model | closed (dev): with 25-100 labels a new model hurts routing (up to -0.02); about 200 labels recovers; full labels: phi +0.005, llama 0. Rule: at least 200 labelled questions before enabling a model | reports/standard/onboarding.md |
| 5 out of distribution | done: pre-registered test on 3,355 questions from 7 never-used datasets (amendment 1: trained on waves 1-2 after the third-wave labels were lost). Router alone −0.0273** vs topic routing (hurts); the shipped system with its unfamiliar-question gate −0.0139** (the gate recovers 70% of the loss; off: −0.032**); most of the loss is the kNN length predictor. Next change: flag 20% instead of 10% (+0.0076** here, +0.0011 in distribution) | reports/ood_test/, reports/ablations_ood/ |
| 6 RouteLLM retrained | closed (dev, its two-model setting): APGR BERT retrained 0.565, MF 0.559, SW 0.514-0.541 (gamma 10-10^4), released BERT 0.492; topic 0.577, ours 0.603 | reports/standard/routellm.md |
| 7 label noise | closed (dev, 600 questions x 4 samples at T=0.7 x 5 models): samples disagree on 16% of cells, greedy label = sample majority on 94%; split-half reliability of the per-question profile 0.86 (0.92 for 4 samples). Oracle on expected success 0.780 vs 0.789 on greedy labels, so the oracle gap is mostly real, not noise; routers rank the same on either label | reports/standard/noise_ceiling.md |
| 8 contamination | closed (7 models): public questions reproduced verbatim (8 words) 5.8-9.3% vs 0-2% for never-published agent-written ones; the overlap gap is significant for every model but similar across models (LCS gap 0.03-0.13), so it inflates absolute scores a little and does not favour one model in routing | reports/standard/contamination.md |
| 9 traffic mix | closed (dev): gain positive under all six mixes | reports/standard/calibration_mix.md |
| 10 calibration | closed (dev): ECE 0.02-0.06; recalibration does not help routing | reports/standard/calibration_mix.md |
| 11 embedding backbone | closed (dev CV): the best router barely moves: +0.0099 with the shipped bge-small, +0.0110 with bge-large, +0.0093 with mxbai-embed-large (+0.0122 with ridge lengths). Only plain kNN gains (+0.0030 with bge-small, +0.0083 bge-large, +0.0056 mxbai). Both large embedders are about 10x bigger, so slower on a laptop CPU; bge-small stays. Descriptive, no paired test between embedders | reports/cv/emb_BAAI_bge-large-en-v1_5/results.md, reports/cv/emb_mixedbread_ai_mxbai_embed_large_v1/results.md |
| 12 corroboration | noted above | |
| 13 per-domain errors (added) | closed (fresh test): 21% of questions no model solves; the router misses a cheaper solver on 10%; regret concentrated in MMLU (23%) and text-to-SQL (13%), where more data does not help; data helps banking77, ARC, FinQA, HotpotQA, SQuAD v2 | reports/error_analysis/domains.md |
| 15 hallucination (added) | closed (fresh test): automatic label on the 63% of questions where it is checkable (agreement with the 20B judge 82%, kappa 0.28); 4B and Granite 16-17%, small models 23%. Shipped: risk shown per model; penalty in balanced mode (+0.017 quality, -0.9 points, +1.1 s; weight 1.0 picked post-hoc from a 3-value sweep); in fast mode it changed nothing (-0.1 points, a hard time budget leaves no alternative). Warning on the riskiest answers: 60% hallucinated vs 13%. Abstention by risk would avoid 36-52% of hallucinations at 10% declined | reports/hallucination/results.md, reports/hallucination/shipped.md, reports/thresholds/results.md |
| 17 unseen kinds of request (added) | closed (leave one dataset out, 16 folds): the router alone is -0.0030 vs topic routing on an unseen dataset. A local-density detector (best of five, AUROC 0.77) flags unfamiliar questions; shipped: flag the questions beyond the 10%-of-familiar threshold, route them by topic + a difficulty measure with Qwen3-4B counted x1.15. Balanced mode on unseen datasets 0.559 at 14.9 s vs 0.554 at 14.4 s (router alone) and 0.541 at 13.8 s (topic); neutral on familiar questions (0.577 at 12.0 s vs 0.575 at 11.8 s). Unweighted topic + difficulty: AUC +0.0008 vs topic; Qwen3-4B fallback (20% flagged) +0.0136 [+0.0072, +0.0194] at about 8 s more. Results depend on the CPU profile's relative speeds: with the research server's own profile the router alone is +0.0009 on unseen datasets. Literature survey of OOD routing methods | reports/remote/results.md, reports/remote/detectors.md, docs/literature_ood.md |
| 16 LLM as router (added) | closed (fresh test, exploratory): Qwen3-1.7B/4B picking or rating difficulty; best variant +0.006 vs topic routing, below the cluster router; -0.035 to -0.17 once its own CPU time counts | reports/llm_router/results.md |
| 14 broken outputs (added) | closed (fresh test), shipped in the demo: reference-free answer checks (format, grounding, schema, syntax) + one retry on the next-best model: +0.016 quality [+0.009, +0.023] for +0.6 s in balanced mode, 13% false alarms | reports/error_analysis/guard.md |
| 18 ablations of the shipped system (added) | closed: every moving part changed one at a time, in distribution (1,584 fresh-test questions) and out of distribution (3,355 from 7 never-used datasets), paired bootstrap with p-values. Clusters (−0.0030*) and kNN lengths (−0.0021*) carry the in-distribution gain; the unfamiliar gate carries the out-of-distribution result (off: −0.032**). Open: a ridge length model (+0.0023* in distribution, also better out of distribution) needs a rebuild from raw labels, and the third-wave raw labels were lost with box C; next labelling round | reports/ablations/, reports/ablations_ood/ |
| 19 high-stakes requests (added) | closed: judge-labelled round (Qwen3-8B; gpt-oss-20b did not fit the shared T4), detector AUROC 0.93 held out, threshold from a 3% false-alarm budget (recall 73%; 36% on real benchmark questions rated high), shipped as a mode override | reports/consequence/results.md |
| 20 latency prediction (added) | improved: bench now measures each model's fixed cost per call and the shown seconds include it (relative timing keeps the evaluation's choices) | scripts/bench_cpu.py, src/llm_router/serve/timing.py |
| 21 shipped artifact's own held-out test (added) | fresh test 3 was lost with box C; replaced by a pre-registered test on 2,000 rows of the locked in-distribution reserve | reports/prereg_reserve_in.md, reports/reserve_test/ |
| 22 balanced mode's price of waiting (added) | measured, choice open: the demo picked Qwen3-4B for +0.10 quality at 2.7x the wait. Balanced can now charge per doubling of the wait (q - k log2(t / t_fastest), machine-speed free) or per doubling plus seconds beyond 15 s. On validation: k = 0.11 halves 4B use (18% -> 9%) for -0.038** quality at equal mean time; k = 0.10 holds quality (+0.007) with 16% 4B; k = 0.08 + 0.02/s beyond 15 s holds quality (-0.007) and is faster on mean, p90 and geometric-mean time. The shipped rule stays the per-second knee until the user picks; real conversation openers (in progress) are the deciding check. Literature on setting the rate: docs/tradeoff_calibration.md | reports/balanced_tradeoff/results.md, reports/balanced_tradeoff/demo_probes.md |
| 23 small talk (added) | closed, shipped: judge round of 491 no-task messages and 363 look-alike tasks; Qwen3-0.6B replies as well as Qwen3-4B (+0.008, p = 0.62) and 4.5 s sooner; detector held out: 99.0% caught, 3.2% false alarms on look-alikes, 0.1% on benchmark questions; flagged messages go to the 0.6B in every mode but deep | reports/no_task/results.md |
| 24 very simple requests (added) | closed: judge round of 209 very simple and 124 medium requests; the 0.6B is level with fast's choice (-0.011, n.s.) and -0.061** below balanced's at 1.8 s vs 8.2 s; detector held out: 71% caught, 0.4% of benchmark questions and 0% of medium requests flagged; per-use-case policy +0.030 (n.s.) and -3.6** s vs balanced; passed all five pre-stated checks | reports/simple_requests/results.md |
| 25 short-prompt rule (added) | closed, negative: the 0.6B is 0.11-0.17 below balanced on short benchmark prompts at every threshold (1-12 words, 4-40 tokens); no threshold meets the stated requirement, shipped switched off | reports/short_prompt_rule/results.md |
| 26 difficulty models from Hugging Face (added) | closed, negative: 12 outside scorers; within-dataset AUROC for "the 0.6B is right" 0.45-0.59 vs 0.63 (our embedding head) and 0.66 (the 0.6B's own confidence); no gain added to the router on the fresh test, two hurt on unseen datasets (-0.016**, -0.012**) | reports/difficulty_models/results.md |
| 27 easy-question signals inside the 0.6B (added) | in progress at packaging: hidden-state probe, yes/no self-assessment P(IK), anchor-text similarity; realistic conversation openers (OpenAssistant) for the balanced setting; decision-algorithm write-up | |
| 28 bare unfamiliar terms (added) | open, seen in the demo: "taverna" and "toaster oven" went to Qwen3-4B because the router predicted a quality gap (they were not flagged as unfamiliar), and the 4B invented an answer the checks passed; the simple-request gate now flags them at P ~ 100% and sends them to the coder model, and it also flags some medium explanations; it was checked on benchmark questions (0.4% false alarms) and matched medium requests (0/17), not on real chat traffic (the realistic-conversations round is that check). Next: a "short unknown term -> ask what is meant" path. The first-letter input glitch (stray ESC from the Windows terminal) is fixed in the CLI (b191ad0) | reports/balanced_tradeoff/demo_probes.md |
