# LLM-as-router on the fresh test (exploratory, not pre-registered)

## Summary (written after the run)

- **Without the router's own CPU cost, no LLM-as-router family beats topic routing except one, and none beats the cluster router.**
  The direct pick is worse than not routing at all (raw: -0.024 for qwen3-1.7b, -0.039 for qwen3-4b vs topic routing).
  Calibrated per model, the pick and the difficulty rating each land at topic routing's level (+0.000 to +0.002, CIs straddle 0).
  Only topic routing plus a difficulty correction gains, with qwen3-1.7b: +0.0059 [+0.0020, +0.0098]. About 40% of that comes
  from its kNN answer-length model: against the length-matched topic router it is +0.0034 [+0.0009, +0.0060]. It is still
  -0.0013 [-0.0041, +0.0015] behind the shipped cluster router, which needs no LLM call.
- **Counting the router's CPU cost, every LLM router loses clearly.** The pick prompt costs 8.7 s with qwen3-1.7b and 22.1 s
  with qwen3-4b; the difficulty prompt costs 5.1 s and 12.8 s. For comparison, always answering with qwen3-0.6b takes 4.0 s.
  Gains vs topic routing fall to -0.035 to -0.084 (1.7b) and -0.099 to -0.172 (4b). Even with the system prompt held in the KV
  cache (secondary), they are -0.024 to -0.051 (1.7b) and -0.072 to -0.098 (4b).
- **The direct pick rarely names the cheapest model that answers correctly: 9.4% (1.7b) and 10.5% (4b).** The router LLMs
  almost never choose qwen3-0.6b (0% and 3% of picks), although it is the cheapest correct model on 49% of answerable questions.
  They mostly choose Qwen3-4B (71% and 52%) or Qwen3-1.7B. They follow "pick a strong model", not "pick the fastest one that suffices".
- **The difficulty rating is nearly constant.** qwen3-1.7b answers "3" on 97% of questions and qwen3-4b on 82%. The signal that
  remains is in the probabilities, which is why only the calibrated versions do anything.
- **A bigger router LLM does not help.** qwen3-4b is no better than qwen3-1.7b on any family and costs 2.5x the overhead.

Exploratory: the prompts, the families and this analysis were not pre-registered. The model facts in the pick prompt come from
README.md and the first locked test / facet reports (`reports/test/results.json`, `reports/facets/facets.md`), not from this
fresh test. The comparisons reuse the fresh test that was already opened for the pre-registered analysis.

Protocol of `scripts/fresh_test.py`: train 3989 + val 876 (wave 1 + wave-2 train, inner split seed 14), fresh test 1584 questions; each family tuned on validation, refit on train+val; path AUC over [4.0 s, 36.5 s]; paired stratified bootstrap B=2000. Every family uses the default kNN answer-length model; only the quality signal differs (topic_trained keeps its own per-model median length; `topic_trained_knnlen` is the length-matched variant).

Router LLM prompts and the A-E model descriptions: `src/llm_router/routers/llm_router.py`; labels: `scripts/llm_router_label.py` -> `runs/llm_router/<router_model>.jsonl` (one request per signal, max_tokens 1, top-20 logprobs, thinking off).

## Rivals

| family | AUC | gain vs topic_trained | 95% CI |
|---|---|---|---|
| no_routing | 0.6034 | +0.0003 | [-0.0047, +0.0049] |
| topic_trained | 0.6031 | +0.0000 | [+0.0000, +0.0000] |
| cluster | 0.6103 | +0.0072 | [+0.0029, +0.0113] |
| topic_trained_knnlen | 0.6056 | +0.0025 | [-0.0004, +0.0054] |

## LLM routers

Overhead = the router model's CPU latency for its prompt + 1 output token (artifacts/cpu_profile.json), added to every model's latency for that router.

| router model | family | AUC | gain vs topic_trained (95% CI) | with overhead: AUC | gain vs topic_trained (95% CI) | mean overhead |
|---|---|---|---|---|---|---|
| qwen3-1.7b | llm_pick_raw | 0.5789 | -0.0242 [-0.0351, -0.0136] | 0.5188 | -0.0843 [-0.0962, -0.0728] | 8.74 s |
| qwen3-1.7b | llm_pick_cal | 0.6036 | +0.0005 [-0.0057, +0.0062] | 0.5349 | -0.0682 [-0.0775, -0.0594] | 8.74 s |
| qwen3-1.7b | llm_difficulty | 0.6046 | +0.0015 [-0.0041, +0.0069] | 0.5639 | -0.0392 [-0.0461, -0.0327] | 5.08 s |
| qwen3-1.7b | topic_llm_difficulty | 0.6090 | +0.0059 [+0.0020, +0.0098] | 0.5679 | -0.0352 [-0.0411, -0.0297] | 5.08 s |
| qwen3-4b | llm_pick_raw | 0.5640 | -0.0391 [-0.0523, -0.0260] | 0.4308 | -0.1723 [-0.1911, -0.1539] | 22.10 s |
| qwen3-4b | llm_pick_cal | 0.6045 | +0.0014 [-0.0045, +0.0067] | 0.4341 | -0.1690 [-0.1878, -0.1516] | 22.10 s |
| qwen3-4b | llm_difficulty | 0.6048 | +0.0017 [-0.0040, +0.0073] | 0.5017 | -0.1014 [-0.1144, -0.0895] | 12.80 s |
| qwen3-4b | topic_llm_difficulty | 0.6066 | +0.0035 [-0.0003, +0.0070] | 0.5043 | -0.0988 [-0.1114, -0.0877] | 12.80 s |

Secondary: overhead if the router keeps its system prompt in the KV cache (only the question and the chat wrapper are prefilled; system turn = 338 tokens for the pick prompt, 92 for the difficulty prompt):

| router model | family | AUC | gain vs topic_trained (95% CI) | mean overhead |
|---|---|---|---|---|
| qwen3-1.7b | llm_pick_raw | 0.5524 | -0.0507 [-0.0616, -0.0403] | 3.85 s |
| qwen3-1.7b | llm_pick_cal | 0.5734 | -0.0297 [-0.0369, -0.0234] | 3.85 s |
| qwen3-1.7b | llm_difficulty | 0.5746 | -0.0285 [-0.0349, -0.0225] | 3.75 s |
| qwen3-1.7b | topic_llm_difficulty | 0.5787 | -0.0244 [-0.0296, -0.0195] | 3.75 s |
| qwen3-4b | llm_pick_raw | 0.5052 | -0.0979 [-0.1120, -0.0853] | 9.68 s |
| qwen3-4b | llm_pick_cal | 0.5270 | -0.0761 [-0.0866, -0.0660] | 9.68 s |
| qwen3-4b | llm_difficulty | 0.5289 | -0.0742 [-0.0852, -0.0645] | 9.42 s |
| qwen3-4b | topic_llm_difficulty | 0.5313 | -0.0718 [-0.0819, -0.0629] | 9.42 s |

Gain vs the cluster router (shipped) and vs the length-matched topic router, without overhead:

| router model | family | gain vs cluster (95% CI) | gain vs topic_trained_knnlen (95% CI) |
|---|---|---|---|
| qwen3-1.7b | llm_pick_raw | -0.0314 [-0.0424, -0.0213] | -0.0268 [-0.0381, -0.0162] |
| qwen3-1.7b | llm_pick_cal | -0.0067 [-0.0116, -0.0020] | -0.0020 [-0.0077, +0.0033] |
| qwen3-1.7b | llm_difficulty | -0.0057 [-0.0106, -0.0009] | -0.0011 [-0.0072, +0.0046] |
| qwen3-1.7b | topic_llm_difficulty | -0.0013 [-0.0041, +0.0015] | +0.0034 [+0.0009, +0.0060] |
| qwen3-4b | llm_pick_raw | -0.0463 [-0.0593, -0.0330] | -0.0417 [-0.0554, -0.0279] |
| qwen3-4b | llm_pick_cal | -0.0058 [-0.0109, -0.0008] | -0.0012 [-0.0075, +0.0044] |
| qwen3-4b | llm_difficulty | -0.0055 [-0.0107, -0.0002] | -0.0008 [-0.0070, +0.0050] |
| qwen3-4b | topic_llm_difficulty | -0.0037 [-0.0072, -0.0003] | +0.0009 [-0.0025, +0.0042] |

Path AUC convention (`curves.path_area`): a latency budget below a router's cheapest operating point is credited with that point's quality. A router whose overhead pushes it past the low budgets is therefore not penalised for missing them, so the with-overhead losses above are, if anything, understated.

## Does the direct pick name the cheapest model that answers correctly?

Cheapest satisfactory model per question (score >= 1 for pass/fail graders, >= 0.8 for graded ones; 1245 of 1584 test questions have one). Share of answerable questions where each model is that target: qwen3-0.6b 49%, qwen3-1.7b 14%, qwen3-4b 9%, qwen2.5-coder-1.5b 22%, granite-4.2-3b 6%.

| router model | agrees with cheapest correct | pick answers correctly | argmax-pick policy: quality / latency (+overhead) | pick share |
|---|---|---|---|---|
| qwen3-1.7b | 9.4% | 77.9% | 0.620 / 21.8 s (30.5 s) | qwen3-0.6b 0%, qwen3-1.7b 28%, qwen3-4b 71%, qwen2.5-coder-1.5b 1%, granite-4.2-3b 0% |
| qwen3-4b | 10.5% | 74.7% | 0.594 / 18.6 s (40.7 s) | qwen3-0.6b 3%, qwen3-1.7b 45%, qwen3-4b 52%, qwen2.5-coder-1.5b 0%, granite-4.2-3b 0% |

(Always naming one model agrees with the cheapest correct model as often as that model's target share above.)

Signal quality: qwen3-1.7b: top-20 mass on a valid letter 0.993, on a valid digit 1.000; difficulty argmax shares 1: 0%, 2: 0%, 3: 97%, 4: 0%, 5: 3%; qwen3-4b: top-20 mass on a valid letter 0.999, on a valid digit 1.000; difficulty argmax shares 1: 2%, 2: 14%, 3: 82%, 4: 2%, 5: 0%.

Single models on this test:

- always:qwen3-0.6b: quality 0.395, latency 4.0 s
- always:qwen3-1.7b: quality 0.548, latency 10.3 s
- always:qwen3-4b: quality 0.657, latency 25.5 s
- always:qwen2.5-coder-1.5b: quality 0.487, latency 10.0 s
- always:granite-4.2-3b: quality 0.582, latency 36.5 s

Selected configurations (validation):

- no_routing: `arm_mean` (val AUC 0.5897)
- topic_trained: `topic[trained]` (val AUC 0.6041)
- cluster: `cluster[k=16,s=5.0]` (val AUC 0.6165)
- topic_trained_knnlen: `topic[trained]+knnlen` (val AUC 0.6114)
- llm_pick_raw@qwen3-1.7b: `llm_pick_raw` (val AUC 0.5550)
- llm_pick_cal@qwen3-1.7b: `llm_pick_cal[C=0.03]` (val AUC 0.5916)
- llm_difficulty@qwen3-1.7b: `llm_difficulty[C=0.03]` (val AUC 0.5971)
- topic_llm_difficulty@qwen3-1.7b: `topic_llm_difficulty[a=30.0,s=20.0,ix=1]` (val AUC 0.6133)
- llm_pick_raw@qwen3-4b: `llm_pick_raw` (val AUC 0.5550)
- llm_pick_cal@qwen3-4b: `llm_pick_cal[C=0.3]` (val AUC 0.5952)
- llm_difficulty@qwen3-4b: `llm_difficulty[C=0.3]` (val AUC 0.5958)
- topic_llm_difficulty@qwen3-4b: `topic_llm_difficulty[a=30.0,s=5.0,ix=0]` (val AUC 0.6076)
