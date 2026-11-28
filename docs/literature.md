# Literature review: local small-model LLM routing

*Compiled 2026-11-28. Every arXiv id below was checked against its arXiv abstract page or a search result that pointed to that page. Items marked **[unverified]** are from memory or secondary sources only.*

**Setting assumed throughout:** 2-4 open models of 4B parameters or fewer, GGUF Q4_K_M, llama.cpp on a laptop CPU. Zero API cost, so "cost" means **latency, generated tokens, and RAM**. We have a few thousand labelled prompts, and four modes: fast, balanced, accurate, deep.

---

## Part A: Routing methods

### A1. Predictive (learned) routers

These routers predict, before any generation, how well each model will do on a prompt, then pick one.

**RouteLLM**: Ong et al., LMSYS / UC Berkeley / Anyscale, ICLR 2025, [arXiv:2406.18665](https://arxiv.org/abs/2406.18665)
- **Idea:** A binary strong-vs-weak router trained on Chatbot Arena preference labels, augmented with golden-label data (MMLU) and LLM-judge labels. It has four router types: similarity-weighted (SW) Elo ranking, matrix factorization (MF), a BERT classifier, and a causal-LLM classifier. It reports more than 2x cost reduction without quality loss, and says routers transfer to model pairs not seen in training.
- **Metrics:** PGR = (q_router − q_weak)/(q_strong − q_weak). APGR averages PGR over the strong-call-rate range. CPT(x%) is the minimum percentage of strong-model calls needed to reach x% PGR. *(Formulas reconstructed from the paper's usage; the exact text was not re-read **[partially unverified]**.)*
- **Training data:** Tens of thousands of pairwise preferences, plus augmentation.
- **Overhead:** SW and MF are almost free once you have an embedding. BERT is about 100M parameters. The causal-LLM router is an 8B model, which is too heavy for us.
- **Strengths:** Good metrics; a threshold knob trades quality for cost.
- **Weaknesses:** Only two models. Preference labels are noisy. Kassem et al. (below) show RouteLLM-style routers make category-driven decisions, for example sending all math and code to the strong model.
- **Fit:** Copy the MF and SW ideas and the APGR/CPT metrics. The binary framing is too narrow for 3-4 models × thinking on/off.

**Hybrid LLM**: Ding et al., Microsoft / UBC, ICLR 2024, [arXiv:2404.14618](https://arxiv.org/abs/2404.14618)
- **Idea:** A DeBERTa router predicts the *quality gap* between a small and a large model. A test-time threshold sets the quality/cost trade-off. Up to 40% fewer large-model calls with no quality drop.
- **Training data:** Responses from both models on the same prompts, scored by BARTScore.
- **Overhead:** One encoder forward pass.
- **Weaknesses:** Two models only. In the 2026 "Routing Plateau" study it ranks near the bottom (66.1% average accuracy versus 77% for the leaders).
- **Fit:** The "predict the gap" framing suits a small-vs-large *cascade decision*. It is weak as a multi-model router.

**Zooter**: Lu et al., Alibaba, NAACL 2024, [arXiv:2311.08692](https://arxiv.org/abs/2311.08692)
- **Idea:** Distil reward-model scores of every model's response into a query-only router (a small encoder), using tag-based label enhancement to reduce reward noise. Only the chosen model runs at inference.
- **Training data:** All models' responses on the training prompts, plus a reward model to score them.
- **Fit:** Reward-model labels are an option for open-ended prompts that have no gold answer. It came out slightly ahead of kNN (77.01% vs 76.95%) in the Routing Plateau study, a difference that is not statistically significant.

**RouterDC**: Chen et al., NeurIPS 2024, [arXiv:2409.19886](https://arxiv.org/abs/2409.19886)
- **Idea:** Fine-tune a small encoder (under 100M parameters) with two contrastive losses. Sample-LLM pulls a query toward the models that answer it well. Sample-sample keeps similar queries together. It reports +2.76% in-distribution and +1.90% out-of-distribution over the best single model.
- **Training data:** Per-model correctness on the training prompts.
- **Weaknesses:** Fine-tuning an encoder on a few thousand prompts risks overfitting, and LLMRouterBench finds the gains vanish under unified evaluation.
- **Fit:** Low. It adds a training loop for little expected gain.

**GraphRouter**: Feng, Shen, You (UIUC), ICLR 2025, [arXiv:2410.03834](https://arxiv.org/abs/2410.03834)
- **Idea:** A heterogeneous graph of task, query and LLM nodes. A GNN predicts the performance and cost on each query-LLM edge, which allows inductive generalisation to new LLMs.
- **Weaknesses:** Complex. In Li 2025 the graph router does not beat kNN or linear models.
- **Fit:** Low. It is only interesting if we add models often.

**EmbedLLM**: Zhuang et al., UC Berkeley, ICLR 2025, [arXiv:2410.02223](https://arxiv.org/abs/2410.02223)
- **Idea:** Learn compact *model* embeddings with an encoder-decoder or MF over a large (model × question) correctness matrix. Uses: routing, and predicting benchmark scores without inference.
- **Fit:** Medium as a concept. Our MF variant (query embedding · model vector) is essentially this. It only pays off with many models; with 3-5 arms, one logistic head per model is equivalent.

**IRT-Router**: Song et al., ACL 2025, [arXiv:2506.01048](https://arxiv.org/abs/2506.01048)
- **Idea:** Item-response theory. Learn latent query difficulty and discrimination plus LLM ability; P(correct) is a logistic function of ability − difficulty. Interpretable, and handles cold start. Tested on 20 LLMs and 12 datasets.
- **Weaknesses:** In the Routing Plateau benchmark, IRT-Router and MIRT are in the bottom group.
- **Fit:** Medium. "Predicted difficulty" is a natural, explainable signal for the *deep* mode (for example, turn on thinking when difficulty is high). A 1-D IRT model on top of embeddings is cheap to add as an ablation.

**Simple baselines that match complex routers (the "kNN" finding)**
- **Li, "Rethinking Predictive Modeling for LLM Routing: When Simple kNN Beats Complex Learned Routers", 2025, [arXiv:2505.12601](https://arxiv.org/abs/2505.12601).** Compares kNN (k = 10/100), linear/logistic, linear MF, MLP, MLP-MF, a graph router and attention routers on frozen, L2-normalised BERT embeddings, with 70/10/20 splits. kNN builds in seconds and answers in about 0.2 ms per query on one CPU core. **Nuance worth stating honestly:**
  - On *utility prediction* (AUC of the cost-quality front), kNN-100 (52.7) is about tied with linear (53.1) and MF (52.9).
  - On *model selection*, linear (42.3) and MLP (42.9) beat kNN (39.8).
  - So "kNN beats complex" really means "simple beats complex": kNN and linear models are both strong. The paper also shows *locality*: prompts close in embedding space have correlated per-model scores, which is why neighbour methods work.
- **LLMRouterBench**: Li et al., Jan 2026, [arXiv:2601.07206](https://arxiv.org/abs/2601.07206). Covers more than 400K instances, 21 datasets, 33 models and 10 baselines. Under unified evaluation most methods converge, and several recent routers, *including commercial ones*, do not reliably beat a simple baseline. The choice of embedding backbone has limited impact. A curated small pool works about as well as a big one. The remaining oracle gap is mostly *model-recall* failures.
- **"The Routing Plateau"**: Lu et al., May 2026, [arXiv:2606.07587](https://arxiv.org/abs/2606.07587). Compares 21 routers on 5 benchmarks with 6 encoders, from MiniLM-L6 to Qwen2.5-0.5B.
  - kNN is top-2 on all five. The top five differ by 0.22 pp, which is not significant under a paired bootstrap.
  - The best routers stay **10-30 pp below the oracle**. Hard queries (those few models solve) account for 53-81% of that gap.
  - More data (300K queries), bigger encoders and end-to-end fine-tuning add only about 1.2 pp.
  - The authors' hypothesis is that query-only routers learn *global average* model strength, and that breaking the plateau needs signals from *partial outputs*. That is an argument for adding a cascade.
- **Older precedent:** RouterBench (below) already used kNN (k = 40, all-MiniLM-L12-v2) and MLP routers. Shnitzer et al., "LLM Routing with Benchmark Datasets", IBM/MIT 2023, [arXiv:2309.15789](https://arxiv.org/abs/2309.15789), cast routing as one binary correctness classifier per model, trained on benchmark data. That is exactly our "per-model logistic" design.
- **UniRoute**: Jitkrittum et al., Google, 2025, [arXiv:2502.08773](https://arxiv.org/abs/2502.08773). Represents each LLM by its error vector over prompt *clusters* (k-means on embeddings) and routes to new, unseen models. A cluster-based router is a cheap, interpretable alternative to kNN.
- **CARROT / SPROUT**: Somerstep et al., 2025, [arXiv:2502.03261](https://arxiv.org/abs/2502.03261). Estimates per-model performance *and* cost per query and picks the best by a linear trade-off. Minimax rate-optimal. Introduces the SPROUT dataset (13 LLMs). This is the same "plug-in estimator + utility" design we propose, now with theoretical backing.

### A2. Cascades

These run a cheap model first and escalate if a quality signal says the answer is bad.

**FrugalGPT**: Chen, Zaharia, Zou (Stanford), 2023, [arXiv:2305.05176](https://arxiv.org/abs/2305.05176)
- **Idea:** Call models sequentially from cheapest to most expensive. A learned scorer (DistilBERT on query + answer) decides whether to accept. Reports up to 98% cost reduction at matched accuracy.
- **Training data:** Every model's answers on the training prompts, plus a scorer trained on them.
- **Overhead:** The cost of every rejected generation, which on CPU is wall-clock latency.
- **Fit:** The principle is good. The scorer is extra work; we can use logprobs instead.

**AutoMix**: Aggarwal, Madaan et al., NeurIPS 2024, [arXiv:2310.12963](https://arxiv.org/abs/2310.12963)
- **Idea:** The small model answers, then *self-verifies* few-shot as an entailment check against the context. A POMDP router turns the noisy verification into "accept, or escalate to the medium or large model". It needs only black-box access. Reports more than 50% compute saved at comparable quality.
- **Weaknesses:** Self-verification by a 0.6-2B model is weak, and the extra verification calls add CPU latency. It was designed around context-grounded QA.
- **Fit:** Low-medium. Logprobs are a cheaper confidence signal locally.

**Cascade routing**: Dekoninck, Baader, Vechev (ETH), ICML 2025, [arXiv:2410.10347](https://arxiv.org/abs/2410.10347)
- **Idea:** Derives the optimal cascading rule, proves that a quality-minus-λ·cost routing rule is optimal, and unifies the two. After each step, the remaining models are re-ranked using updated quality estimates.
- **Key finding:** *Good quality estimators are the critical factor*, more than the strategy itself.
- **Fit:** High. It is the theory behind "router + optional logprob cascade". Our router's P(correct) is the ex-ante estimate, and the small model's logprob updates it ex-post.

**Mixture-of-Thoughts cascades**: Yue et al., ICLR 2024, [arXiv:2310.03094](https://arxiv.org/abs/2310.03094)
- **Idea:** Sample several weak-model answers, using both Chain-of-Thought and Program-of-Thought. If they *agree* (vote or verification consistency), accept; otherwise escalate. Matches GPT-4 accuracy on reasoning tasks at about 40% of the cost.
- **Fit:** Medium. Answer consistency is a strong, training-free signal for math and short answers. But sampling k times on CPU multiplies latency, so it suits only *accurate/deep* modes with a tiny first model.

**Token-level confidence deferral**: Gupta et al., Google, ICLR 2024, [arXiv:2404.10136](https://arxiv.org/abs/2404.10136)
- **Idea:** Sequence-level probability is length-biased. Use *quantiles* of per-token log-probabilities as the deferral signal, and optionally learn a post-hoc deferral model on these features plus embeddings.
- **Fit:** High. llama.cpp exposes per-token logprobs for free. A tiny logistic model on [mean logprob, 10th-percentile logprob, min logprob, length] predicts whether the small model's answer is correct.

**ProbeDirichlet / RouterXBench**: Wu et al., Feb 2026, [arXiv:2602.11877](https://arxiv.org/abs/2602.11877)
- **Idea:** Estimate local-model uncertainty from *hidden states* before generating, for local-to-cloud routing. It reports clear gains over logprob and embedding baselines and introduces the RouterXBench evaluation framework.
- **Fit:** Interesting but needs hidden-state access. llama-cpp-python can return embeddings, but this is out of scope for a take-home.

### A3. Semantic and rule-based routing (relevant to "modes")

**semantic-router**: Aurelio Labs, [github.com/aurelio-labs/semantic-router](https://github.com/aurelio-labs/semantic-router)
- **Idea:** A Python library in which each route is a handful of example utterances. The query is embedded and matched to the nearest route above a similarity threshold, with an optional hybrid dense+sparse mode. No LLM call.
- **Training data:** Tens of hand-written examples per route.
- **Fit:** A strong *baseline* to beat. It is essentially 1-NN to hand-written prototypes, used to detect intent such as "code" (send to the coder) or "math" (send to thinking). The API changed from `RouteLayer` to `SemanticRouter`.

**NVIDIA LLM Router blueprint**: [github.com/NVIDIA-AI-Blueprints/llm-router](https://github.com/NVIDIA-AI-Blueprints/llm-router)
- **Idea:** A proxy that calls a classifier and maps the class to a model through a policy table, either by task or by complexity.
- **Classifier:** [nvidia/prompt-task-and-complexity-classifier](https://huggingface.co/nvidia/prompt-task-and-complexity-classifier) is a DeBERTa-v3-base model with 11 task types and 6 complexity dimensions (creativity, reasoning, contextual knowledge, domain knowledge, constraints, few-shot), trained on 4,024 human-annotated prompts. It is under the NVIDIA Open Model License. A v2 with "intent/auto" neural routing is marked experimental **[v2 details unverified]**.
- **Fit:** Good *rule-based baseline*. The classifier's outputs could also serve as extra router features, at the cost of one DeBERTa pass, roughly 20-50 ms on CPU **[estimate]**.

**Arch-Router**: Tran et al., Katanemo, 2025, [arXiv:2506.16655](https://arxiv.org/abs/2506.16655); model [katanemo/Arch-Router-1.5B](https://huggingface.co/katanemo/Arch-Router-1.5B)
- **Idea:** "Preference-aligned routing." Users write natural-language policies as Domain/Action descriptions mapped to models, and a fine-tuned Qwen2.5-1.5B (43K training examples) generates the matching policy name. Reports a routing score of 93.17%. New models or policies need no retraining.
- **Weaknesses:**
  - Optimises *policy match*, not answer correctness.
  - A 1.5B generative router on CPU costs hundreds of ms, as much as answering with our smallest model.
  - Ambiguous or overlapping policies hurt it, as the authors note.
  - Licensed under the Katanemo license, not a standard OSI license.
- **Fit:** Conceptually the closest work to our "modes": the user states a preference, and the router honours it. We get the same controllability more cheaply by putting the preference in the *utility function*, not the classifier.

**vLLM Semantic Router**: Liu, Chen et al., 2026, [arXiv:2603.04444](https://arxiv.org/abs/2603.04444); the companion "When to Reason" paper is [arXiv:2510.08731](https://arxiv.org/abs/2510.08731)
- **Idea:** Production framework that combines 13 signal types (heuristics, classifiers, safety) with Boolean policies and 13 selection algorithms. The "When to Reason" paper routes simple queries to non-reasoning mode and complex ones to chain-of-thought mode.
- **Fit:** Supports the "deep" mode design. Note the industry trend of treating **reasoning on/off as a routing decision**.

**Reasoning-mode routing (directly relevant to "deep")**
- **Route-to-Reason (RTR)**, [arXiv:2505.19435](https://arxiv.org/abs/2505.19435), treats (model × reasoning strategy) pairs as arms. On Qwen3-4B: non-thinking scores 73.4% with 592 tokens, thinking scores 82.4% with 3,113 tokens, and RTR scores 83.8% with 1,321 tokens.
- **SynapseRoute**, [arXiv:2507.02822](https://arxiv.org/abs/2507.02822), reports that about 58% of medical questions are solved without thinking. Routing thinking on/off beat always-thinking (0.839 vs 0.827) while using 37% less time.
- **Implication:** Model each (model, thinking flag) pair as a separate arm with its own predicted quality and latency.

### A4. Online / bandit routing and LLM-as-router

**MixLLM**: Wang et al., ASU / NEC Labs, NAACL 2025, [arXiv:2502.18482](https://arxiv.org/abs/2502.18482)
- **Idea:** A contextual bandit. Tag-enhanced query embeddings (InsTag) feed lightweight per-LLM quality and cost predictors. A meta-decision maker adds a latency penalty to avoid congestion. Continual training from feedback, and LLMs can be added or retired. Reports 97.25% of GPT-4 quality at 24.18% of the cost.
- **Fit:** The architecture is ours (per-model predictors plus a utility with a latency term). The online part only matters if we collect live feedback, which is optional.

**PickLLM**: Sikeridis et al., 2024, [arXiv:2412.12170](https://arxiv.org/abs/2412.12170)
- **Idea:** RL over the LLM set (a learning automaton, or stateless Q-learning) with a weighted reward of cost, latency and accuracy.
- **Weaknesses:** Mostly *non-contextual*, so it learns a session-level preference and not per-prompt routing.
- **Fit:** Low. Only the reward-weighting idea is relevant.

**Contextual bandits under context drift**: [arXiv:2506.17670](https://arxiv.org/abs/2506.17670)
- **Idea:** Online multi-LLM selection as a contextual bandit. *(Title seen in search results; contents **[unverified]**.)*

**Tryage**: Hari & Thomson (Caltech), 2023, [arXiv:2308.11601](https://arxiv.org/abs/2308.11601)
- **Idea:** A perceptive router (a small LM) predicts each model's downstream loss on the prompt, then optimises that prediction plus user-flag constraints such as size and recency. Reports picking the optimal model 50.9% of the time, against 23.6% for GPT-3.5 used as a router.
- **Fit:** An early "LLM as router plus constraint flags" design, close in spirit to our modes. Its result also suggests a general LLM prompted to route performs poorly, which argues against using one of our 4B models as the router.

**Router-R1**: [arXiv:2506.09033](https://arxiv.org/abs/2506.09033)
- **Idea:** An LLM trained with RL to route and aggregate over multiple rounds.
- **Fit:** Far too heavy for CPU. Listed for completeness.

### A5. Benchmarks and evaluation methodology

**RouterBench**: Hu et al., Martian, ICML 2024 workshop **[venue unverified]**, [arXiv:2403.12031](https://arxiv.org/abs/2403.12031)
- **Data:** More than 405K precomputed inference outcomes covering 11 models × 8 datasets, so routers can be evaluated *without running inference*.
- **AIQ metric:** The area under a router's *non-decreasing convex hull* in the cost-quality plane, normalised over [c_min, c_max].
- **Zero router:** A probabilistic mixture of fixed models along their joint convex hull. A router "counts" only if it beats this.
- **Oracle:** Picks the cheapest of the best-scoring models.
- **Finding:** Its kNN and MLP predictive routers *did not significantly beat the Zero router*.

**RouterEval**: Huang et al., Findings of EMNLP 2025, [arXiv:2503.10657](https://arxiv.org/abs/2503.10657)
- **Data:** More than 200M performance records over 8,500+ models and 12 evaluations.
- **Finding:** A "model-level scaling-up" effect. With a decent router, adding candidates can beat the best single model, but most existing routers leave a lot on the table.

**RouterArena**: Lu et al., ICLR 2026, [arXiv:2510.00202](https://arxiv.org/abs/2510.00202)
- **Design:** An open leaderboard of routers, including commercial ones, on a dataset organised by Dewey-decimal domains with difficulty levels, scored on many metrics.
- **Criticism:** LLMRouterBench points out that RouterArena uses different model pools per router, which undermines comparability.

**LLMRouterBench** ([arXiv:2601.07206](https://arxiv.org/abs/2601.07206)) and **Routing Plateau** ([arXiv:2606.07587](https://arxiv.org/abs/2606.07587)) are summarised in A1. They are the main 2026 sources for *unified* evaluation: same splits, a hyperparameter sweep for every method, paired bootstrap, and concordance alongside accuracy.

**SPROUT** (in CARROT, [arXiv:2502.03261](https://arxiv.org/abs/2502.03261)) is a price-aware routing dataset covering 13 LLMs, hosted on Hugging Face under the CARROT-LLM-Routing organisation **[HF availability not opened]**.

**Pitfalls papers**
- **Kassem, Schölkopf, Jin, "How Robust Are Router-LLMs?"**, 2025, [arXiv:2504.07113](https://arxiv.org/abs/2504.07113). The DSC benchmark shows routers make *category-driven* decisions: a BERT router sends all code and math to the strongest model and routes jailbreaks to the weaker one. Reported router gains can come from a "send hard-looking categories up" heuristic.
- **RouterXBench** ([arXiv:2602.11877](https://arxiv.org/abs/2602.11877)) shows most evaluations are in-distribution only, and proposes ability, scenario-alignment and cross-domain robustness axes.
- **"Who Routes the Router: Rethinking the Evaluation of LLM Routing Systems"**, a NeurIPS 2025 poster ([neurips.cc/virtual/2025/poster/122471](https://neurips.cc/virtual/2025/122471)), argues that the query set, pool composition and metrics drive conclusions. **[No arXiv id found; authors not verified.]**
- **LLM-judge bias:** Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena", 2023, [arXiv:2306.05685](https://arxiv.org/abs/2306.05685), documents *position*, *verbosity* and *self-enhancement* bias, with about 80% agreement with humans for strong judges. This matters because our candidates share a family, and a Qwen-family judge would favour Qwen-like answers.
- **Leakage:** Not studied as a router-specific topic, as far as these searches found. Three risks follow from the papers above:
  - Near-duplicate prompts split across train and test inflate kNN.
  - Dataset identity is trivially predictable from the embedding, so a router can learn "dataset → best model" instead of per-prompt routing. This is the "global average" failure that the Routing Plateau paper describes.
  - Benchmark contamination of the candidate models themselves.

### A6. Taxonomy

| Family | Examples | Decision signal | Needs | Router overhead on CPU | Fit for us |
|---|---|---|---|---|---|
| Rule / prototype | semantic-router, NVIDIA blueprint, Arch-Router | intent/task class → policy | hand-written examples, or a classifier | ~5 ms (embedding) to ~300 ms+ (1.5B generative) | **Baseline**, plus a mode policy |
| Non-parametric predictive | kNN (RouterBench, Li 2025), UniRoute clusters | neighbours' per-model scores | full response matrix | <1 ms + embedding | **Primary** |
| Parametric predictive | per-model logistic/MLP (Shnitzer), MF (RouteLLM, EmbedLLM), IRT-Router, CARROT | P(correct \| x, m) and cost | full response matrix | <1 ms + embedding | **Primary**, compare against kNN |
| Fine-tuned encoder | RouterDC, Zooter, Hybrid LLM, RouteLLM-BERT | contrastive or distilled scores | matrix + GPU fine-tune | 10-50 ms | Low (overfits on a few thousand prompts) |
| Graph / RL LLM-router | GraphRouter, Router-R1 | GNN / policy LLM | large data | high | No |
| Cascade (post-hoc) | FrugalGPT, AutoMix, MoT, token-logprob deferral | confidence of a generated answer | small-model outputs + labels | one extra generation when escalating | **Optional layer** |
| Unified | Cascade routing (ETH) | ex-ante + ex-post quality estimate | both | as above | Theoretical justification |
| Online bandit | MixLLM, PickLLM | reward feedback | live feedback | <1 ms | Optional extension |
| Reasoning-mode routing | RTR, SynapseRoute, vLLM-SR | P(gain from thinking) | think/no-think outcomes | <1 ms | **Treat thinking as an arm** |

### A7. What we chose and why

**Recommendation (the evidence supports the expected design, with three amendments):**

1. **Arms = (model, thinking flag) pairs.** For example: Qwen3.5-0.8B no-think, 2B no-think, 4B no-think, 4B think, plus a coder. This is supported by RTR and SynapseRoute; deep mode becomes "allow thinking arms".

2. **Per-arm quality predictor on frozen sentence embeddings.**
   - Use a small embedder such as all-MiniLM-L6-v2 or bge-small (about 5 ms on CPU). LLMRouterBench and the Routing Plateau paper both find the encoder matters little.
   - Fit **kNN (k tuned, distance-weighted)** and **per-arm logistic regression**. Add **MF** as a third variant: one model vector per arm, which shares statistical strength between arms.
   - Choose by validation, and also try an ensemble average. Li 2025 shows kNN wins on utility prediction while linear models win on selection, so do not pre-commit to kNN.
   - Optionally add cheap features: prompt length, has-code, has-digits, and NVIDIA task/complexity logits.

3. **Per-arm latency predictor.**
   - Latency ≈ prefill(prompt_len) + n_out × t_per_token(arm).
   - Predict n_out (log-scale) by kNN or linear regression on the same embedding; this matters for thinking arms, whose output length varies 5x.
   - Measure per-token speed on the target CPU.

4. **Mode = utility function, not a separate model.** Choose U(a | x) = P̂(correct | x, a) − λ_mode · L̂(x, a), with an optional hard SLA (L̂ ≤ budget_mode):
   - **fast:** large λ, or a hard budget such as 2 s.
   - **balanced:** λ set at the knee of the validation Pareto curve.
   - **accurate:** λ ≈ 0 over non-thinking arms.
   - **deep:** λ ≈ 0 over all arms, including thinking.

   This is the CARROT/MixLLM/cascade-routing "plug-in estimator + linear trade-off" rule, which Dekoninck et al. prove optimal given good estimates. It gives the controllability that Arch-Router and Tryage target, without a generative router.

5. **Optional logprob cascade (balanced and accurate modes).**
   - When the router's top choice is a small arm and P̂ is not confidently high, generate with it. Compute token-logprob quantiles (Gupta et al.), and pass them with the router's prior to a tiny logistic "accept" model. Escalate if P(accept) < τ_mode.
   - The Routing Plateau paper's diagnosis (query-only routers plateau 10-30 pp under the oracle, mostly on hard queries) is the strongest argument for including this. A partial-output signal is exactly what it says is missing.
   - On CPU, an escalation costs the small model's latency, so report it honestly.

6. **Challenge to the expected plan:**
   - **Routing gains need complementarity.** LLMRouterBench and RouterEval show routing gains come from *complementary* models. A pool of nested sizes from one family (Qwen 0.8B/2B/4B) is mostly ordered: the 4B usually dominates. The router then mainly trades latency for accuracy, and the accuracy-above-best-single gain will be small.
   - **To show "beats basic routing" on accuracy, include at least one model with a different skill profile:** a code specialist, or a different family (Granite/SmolLM3/Phi-4-mini/Ministral).
   - **Expect the headline result to be latency-at-matched-accuracy (CPT-style), not accuracy-above-best-model.**
   - **The rule baselines must be strong, and the "Zero router" (a convex mix of fixed models) must be in every plot.**

### A8. Evaluation practices to copy

1. **Precompute the full response matrix.** Run every arm on every prompt, with correctness, output tokens, measured latency and logprobs. Then evaluate *all* routers offline on identical, fixed train/val/test splits (RouterBench, LLMRouterBench, Routing Plateau). Tune every method's hyperparameters on the same validation split, so baselines get equal effort.
2. **Always plot against the reference points.** These are the oracle, random, each single arm, and the **Zero router / convex hull of single arms** (RouterBench AIQ).
   - Report AIQ, i.e. the area under the non-decreasing hull over a shared latency range.
   - Report APGR and **CPT(50%/80%)** in "% of calls to the large arm" or "% of large-arm latency" (RouteLLM).
   - Report the gap closed toward the oracle.
3. **Strong simple baselines plus significance.**
   - Baselines: kNN, logistic, semantic-router prototypes, a task-classifier rule, and "always best single arm".
   - Use paired bootstrap confidence intervals over test prompts, and several seeds/splits (Routing Plateau).
   - Report concordance or AUROC of P̂(correct) as well as end accuracy, since estimator quality is the lever (Dekoninck et al.).
4. **Out-of-distribution and per-category breakdowns.**
   - Run a leave-one-dataset-out evaluation (RouterXBench, RouterBench generalisation).
   - Show per-category routing distributions, to expose "all math goes to the big model" heuristics (Kassem et al.).
   - De-duplicate near-identical prompts across splits (cosine > 0.95) to prevent kNN leakage.
   - Add a "dataset-ID only" baseline router to show we beat dataset-level routing.
5. **Prefer verifiable grading; audit any judge.**
   - Use exact-match, unit-test or IFEval-style checkers wherever possible.
   - For open-ended items, use a judge from a *different family* than the candidates, swap positions, control for length, and validate the judge on a hand-labelled subset (Zheng et al. 2023).
   - Count router overhead (embedding time) and escalation latency in end-to-end wall-clock numbers.

---

## Part B: Model landscape (late 2026)

All repos below were checked on Hugging Face pages for license and file sizes. None showed a gating or access-request notice. GGUF sizes are as listed on the file tree, in decimal GB. *Not verified for any repo: whether llama-cpp-python's bundled llama.cpp supports the architecture. Newer architectures (Qwen3.5's Gated DeltaNet hybrid, LFM3, K2-Horizon, Granite 4.2) may need a recent llama.cpp build or `llama-server`. Test loading early.*

### B1. Candidate pool models (≤ ~4B)

| Role | Model | GGUF repo (ungated) | Q4_K_M file | Size | License | Thinking switch |
|---|---|---|---|---|---|---|
| Tiny | **Qwen3.5-0.8B** (Feb-Mar 2026) | `unsloth/Qwen3.5-0.8B-GGUF` | `Qwen3.5-0.8B-Q4_K_M.gguf` | 0.53 GB | Apache-2.0 | `enable_thinking` via chat-template kwargs. **Default OFF** for 0.8B; card warns of thinking loops. No `/think` soft switch. |
| Tiny (alt) | Qwen3-0.6B (2025) | `unsloth/Qwen3-0.6B-GGUF` | `Qwen3-0.6B-Q4_K_M.gguf` | 0.40 GB | Apache-2.0 | `/think` `/no_think` + `enable_thinking` |
| Small | **Qwen3.5-2B** | `unsloth/Qwen3.5-2B-GGUF` | `Qwen3.5-2B-Q4_K_M.gguf` | 1.28 GB | Apache-2.0 | `enable_thinking`. MMLU-Pro 55.3 non-think / 66.5 think. |
| Small (alt) | Qwen3-1.7B | `unsloth/Qwen3-1.7B-GGUF` (official `Qwen/Qwen3-1.7B-GGUF` has **Q8_0 only**) | `Qwen3-1.7B-Q4_K_M.gguf` | 1.11 GB | Apache-2.0 | `/think` `/no_think` |
| Large | **Qwen3.5-4B** | `unsloth/Qwen3.5-4B-GGUF` | `Qwen3.5-4B-Q4_K_M.gguf` | 2.74 GB | Apache-2.0 | `enable_thinking`, **default ON** (set false for non-think arms). MMLU-Pro 79.1, GPQA-D 76.2 (vendor numbers, presumably thinking). |
| Large (alt, stable arch) | Qwen3-4B | `Qwen/Qwen3-4B-GGUF` (official) | `Qwen3-4B-Q4_K_M.gguf` | 2.50 GB | Apache-2.0 | `/think` `/no_think` + `enable_thinking` |
| Large non-think (alt) | Qwen3-4B-Instruct-2507 (a separate Thinking-2507 also exists) | `unsloth/Qwen3-4B-Instruct-2507-GGUF` | `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | 2.50 GB | Apache-2.0 | none (non-thinking only) |
| **Code specialist** | **Qwen2.5-Coder-1.5B-Instruct** | `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` (official) | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | 1.12 GB | Apache-2.0 | none |
| Code (avoid) | Qwen2.5-Coder-3B-Instruct | `Qwen/Qwen2.5-Coder-3B-Instruct-GGUF` | Q4_K_M | 2.1 GB | **qwen-research (non-commercial)** | none |
| Other family, reasoning | **Granite 4.2 3B** (IBM, 2026-08-25) | `ibm-granite/granite-4.2-3b-GGUF` (official) | Q4_K_M (filename not shown; check the tree) | 2.24 GB | Apache-2.0 | `enable_thinking` on/off **+ `low_effort`**. Vendor: AIME25 78.3, LCB v6 69.7, MMLU-Pro 67.8. |
| Other family, reasoning | SmolLM3-3B (HF, 2025) | `ggml-org/SmolLM3-3B-GGUF` | `SmolLM3-Q4_K_M.gguf` | 1.92 GB | Apache-2.0 | `/think` `/no_think` (default think) |
| Other family | Phi-4-mini-instruct (3.8B, MSFT) | `unsloth/Phi-4-mini-instruct-GGUF` | `Phi-4-mini-instruct-Q4_K_M.gguf` | 2.49 GB | MIT | none |
| Other family | Ministral 3 3B Instruct 2512 (Mistral) | `mistralai/Ministral-3-3B-Instruct-2512-GGUF` (official) | Q4_K_M (tag `:Q4_K_M`) | 2.15 GB | Apache-2.0 | none (a separate `-Reasoning-2512-GGUF` exists) |
| Newest (2026, bleeding-edge) | MiniCPM5-2B (OpenBMB) | `openbmb/MiniCPM5-2B-GGUF` | Q4_K_M (tag) | 1.56 GB | Apache-2.0 | `enable_thinking` (no GGUF toggle documented) |
| Newest | LFM3-1.7B (Liquid) | `LiquidAI/LFM3-1.7B-GGUF` | Q4_K_M (tag) | 1.10 GB | **LFM Open License v1.0** (custom) | none documented. Needs llama.cpp ≥ b11960. |
| Newest | K2-Horizon-3.7B (MBZUAI IFM, Sep 2026) | `IFM/K2-Horizon-3.7B-GGUF` | Q4_K_M (tag) | 3.16 GB (about 5B total params) | Apache-2.0 | `reasoning_effort` low/med/high. Needs llama.cpp ≥ b11454. |
| Note | Gemma 4 E2B/E4B (Apr 2026) | `unsloth/gemma-4-E4B-it-GGUF` | `gemma-4-E4B-it-Q4_K_M.gguf` | 4.98 GB (8B with embeddings) | **Apache-2.0, ungated** (new for Gemma 4) | `<\|think\|>` token in the system prompt |

Notes:
- The Artificial Analysis "tiny (≤4B)" leaderboard currently ranks K2-Horizon-3.7B, LFM3-1.7B, MiniCPM5-2B and Granite 4.2 3B above Qwen3.5-2B. We did not independently verify these vendor and leaderboard numbers.
- Gemma 4 E4B is over our size and RAM budget. E2B was not checked.
- Llama 3.x repos remain gated.

**Recommended pool:**
- **Primary (3 models, 5 arms):**
  - Qwen3.5-0.8B (no-think): the fast arm.
  - Qwen3.5-2B (no-think).
  - Qwen3.5-4B (no-think and think): the accurate and deep arms.
  - Qwen2.5-Coder-1.5B-Instruct as the fourth model: the complementary specialist.
  - Total RAM about 5.7 GB at Q4_K_M, so all can be loaded simultaneously on a 16 GB laptop.
- **For family diversity**, swap one slot for **Granite 4.2 3B** (Apache-2.0, three reasoning levels, strong vendor scores, official IBM GGUF) or SmolLM3-3B.
- **If Qwen3.5's hybrid architecture is slow or unsupported in llama-cpp-python**, fall back to Qwen3-0.6B / 1.7B / 4B. These have a stable architecture and `/no_think` soft switches.
- Run every arm's CPU tokens/s and the time to first token in a 5-minute smoke test before committing.

### B2. Judge models (llama.cpp, Q4-class; use a different family from the candidates)

Because the candidates are mostly Qwen, prefer **non-Qwen judges** to avoid self-preference bias. Leave about 1.5-3 GB headroom for KV cache and compute buffers.

| GPU | Judge | GGUF repo | File | Size | License / family |
|---|---|---|---|---|---|
| **T4 16 GB** | gpt-oss-20b (MoE, about 3.6B active **[active count from memory]**) | `ggml-org/gpt-oss-20b-GGUF` | `gpt-oss-20b-MXFP4.gguf` (native MXFP4; no Q4_K_M needed) | 12.1 GB | Apache-2.0 **[license from memory]** / OpenAI |
| **T4 16 GB** | Phi-4 (14B) | `unsloth/phi-4-GGUF` | `phi-4-Q4_K_M.gguf` | 8.89 GB | MIT **[license from memory]** / Microsoft |
| **A10G 24 GB** | Gemma 4 31B-it | `unsloth/gemma-4-31B-it-GGUF` | `gemma-4-31B-it-Q4_K_M.gguf` | 18.3 GB | Apache-2.0 / Google |
| **A10G 24 GB** | Mistral-Small-3.2-24B-Instruct-2506 | `unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF` | `Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf` | 14.3 GB | Apache-2.0 / Mistral |

Alternatives:
- `unsloth/Qwen3.5-27B-GGUF` → `Qwen3.5-27B-Q4_K_M.gguf`, 16.7 GB, fits an A10G and is likely strongest. **It is the same family as the candidates**, so use it only as a cross-check.
- `unsloth/gemma-4-26B-A4B-it-GGUF` → `gemma-4-26B-A4B-it-UD-IQ4_XS.gguf`, 13.6 GB, is a tight but possible non-Qwen option for a T4.
- gpt-oss-20b also fits an A10G comfortably and can be the second A10G judge, for example if 31B throughput is too low.

---

## Sources

The main sources are linked inline above. Other sources used:
- Hugging Face model cards and file trees: `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-0.8B`, `ibm-granite/granite-4.2-3b`, `openbmb/MiniCPM5-2B`, `HuggingFaceTB/SmolLM3-3B`, `google/gemma-4-E4B-it`, `nvidia/prompt-task-and-complexity-classifier`.
- The Artificial Analysis tiny-model leaderboard: [artificialanalysis.ai/models/open-source/tiny](https://artificialanalysis.ai/models/open-source/tiny).
- The Google Open Source blog post on the Gemma 4 Apache-2.0 license (2026-03/04).
