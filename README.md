# LLM Router: local, zero-cost routing between small open models

A router that sends each question to the most suitable of five small open models, all running locally on a
laptop CPU. No paid APIs, no cloud services, no keys.

## At a glance

- **What it does.** For every question it predicts, for each model, the chance of a right answer, the seconds it
  will take and the risk of a made-up answer. A routing mode then picks the model, and the decision is shown.
- **Headline result.** On 5,731 never-seen questions the pre-registered router beats trained topic routing by
  **+0.0085 path AUC [+0.0053, +0.0117]**, and the gain grows with training data. The shipped router beats it by
  +0.0049 [+0.0026, +0.0071].
- **What the gates add.** Small talk goes to the smallest model (as good as the largest, 4.5 s sooner). Very simple
  requests go to a small model. High-stakes requests go to the most accurate one, with a warning.
- **What did not work.** Cascades, an LLM as router, outside difficulty models, a short-prompt rule and four other
  ways to price waiting. Each is kept, with its numbers.
- **Where to look.**

  | to | read |
  |---|---|
  | run the demo | [Quick start](#quick-start-demo-laptop) |
  | see the evidence | [Results](#results) |
  | see the slides | [docs/slides.pdf](docs/slides.pdf) |
  | see the production plan | [docs/production_design.md](docs/production_design.md) |
  | check a claim | [reports/](reports/), one folder per experiment |

## Routing modes

| mode | what it optimises |
|---|---|
| `fast` | best predicted quality within a latency budget (promise: 90% of answers within 11.8 s) |
| `balanced` (default) | predicted quality minus hallucination risk minus 0.017 per second of wait (the knee of the validation curve; re-selected by leaving one dataset out) |
| `accurate` | highest predicted correctness, penalising uncertain predictions |
| `deep` | completeness and reasoning depth: Qwen3-4B with thinking on |

Every answer shows the selected model, the predicted quality and latency of every model, a one-line
reason, and (with `--vs-basic`) what plain topic routing would have chosen.

**How balanced prices waiting.** Balanced charges a fixed 0.017 of quality per second of predicted wait.
The alternatives were compared by leaving one of the 20 benchmark datasets out at a time, under a rule written
down beforehand ([reports/balanced_tradeoff/decision.md](reports/balanced_tradeoff/decision.md)). None was both
as good and as fast (\*\* p < 0.01):

| alternative to the shipped rule (quality 0.552 at 12.6 s) | quality | seconds |
|---|---|---|
| a quality floor: never a model predicted more than 0.10 below the best | +0.087\*\* | 24.0 |
| a price per doubling of the wait, plus that floor | +0.083\*\* | 24.0 |
| no hallucination penalty | −0.014\*\* | 11.5 |
| accuracy scaled by a time score, ×(1 ± 28%) (validation only) | −0.004 (n.s.) | 16% slower |

The floor and the per-doubling price stay in the code, switched off (`max_gap`, `time_curve`).

Larger models were used only offline, to grade the training data.

## Quick start (demo laptop)

Requirements: Python 3.10+, 8 GB free RAM, about 8 GB free disk, a CPU with AVX2. No GPU.

```powershell
git clone <this repo> llm_routing; cd llm_routing
python -m venv .venv; .\.venv\Scripts\Activate.ps1      # macOS/Linux: source .venv/bin/activate
pip install -e ".[demo]"
python scripts/download_models.py        # 5 GGUF files from Hugging Face into models/ (about 7 GB, one-off)
llm-router bench                         # this machine's speed per model + timing calibration (a few minutes)
llm-router run samples/sample_inputs.txt --vs-basic --max-resident 2
```

**In the interview** (3 new questions):

```powershell
llm-router chat --max-resident 2         # type a question; ':mode fast', ':compare', ':q'
llm-router ask "<question>" --compare-modes --vs-basic   # one question, decision under every mode
```

Other options:

```powershell
llm-router run questions.txt --mode fast --out transcript.jsonl   # any file of questions
llm-router run questions.txt --route-only --compare-modes         # decisions only, no generation
```

* Input files can be `.txt` (questions separated by blank lines, or one per line), `.jsonl`
  (`question` field), `.json` (a list) or `.csv` (`question` column).
* Memory, measured on the sample file: `--max-resident 2` (models load on demand, 1–2 s each)
  peaks at **7.5 GB** and took the same total time as `--preload`, which keeps all five models
  loaded and peaks at **14.6 GB**. Use `--max-resident 2` unless the laptop has 24 GB or more.
* **Timing on any laptop.** `llm-router bench` (a few minutes, once per machine) measures each model's
  speed here and calibrates on a set shipped in the artifact (`calib.npz`: labelled questions the
  router did not train on). Two timings, chosen per run with `--timing`:
  - `relative` (default): routing decisions use the reference speed profile the router was evaluated
    on (`artifacts/cpu_profile.json`), so any laptop, fast or slow, makes the **same choices as the
    evaluation and uses the models in the same proportions**. `bench` stores one speed factor, and the
    predicted seconds are shown in this machine's time.
  - `absolute`: decisions use this machine's own measured speeds, with the two speed-dependent mode
    settings refitted (balanced: the knee of this machine's quality-time curve; fast: the planning
    budget for "90% within 11.8 s"). A model that is relatively fast here is used more.
  `bench` prints the speed factor and the model usage under both timings. It writes only
  machine-local files (`artifacts/cpu_profile.local.json`, `artifacts/router/local_calibration.json`).
  Without `bench`, decisions are the same and times are shown in the reference machine's seconds.
* The prebuilt `llama-cpp-python` CPU wheel needs AVX2. On an older CPU, build it from source
  (`pip install llama-cpp-python --no-binary :all:`), or run llama.cpp's `llama-server` per model
  and pass `--backend server --server-urls urls.json` (`{"model-id": "http://127.0.0.1:8081"}`).

## What the demo shows

For every question: a table of every model's predicted quality, time and hallucination risk, then
short `-` lines: the mode, the chosen model and why, any warning (unfamiliar question, high
hallucination risk, high-stakes request), what topic routing would pick (`--vs-basic`) and the
routing time (35–160 ms; under a second for the first question while the embedder loads). Then the
streamed answer, its real time against the prediction, and the answer checks: every answer is checked
without a reference (empty, cut off, not one of the listed options, unknown function or argument,
invalid JSON, SQL against the given schema, Python syntax, not found in the given passage), and a
failed check retries once with the next-best model (`--no-check` turns this off).

Routing of typical demo messages with the shipped artifact (T4 demo checkout: per-second balanced, simple-request
gate at its stricter 0.985 threshold):

| message | balanced | fast | why |
|---|---|---|---|
| "yo", "i love toast" | qwen3-0.6b | qwen3-0.6b | no-task gate |
| "how much is 2+2" | qwen3-1.7b | qwen3-1.7b | the mode's own choice |
| "what's the capital of Canada?" | qwen3-4b | qwen3-4b | the mode's own choice (facts need the larger model) |
| "SQL for the 5 most recent orders", "how to python code a list", "taverna", "toaster oven" | qwen2.5-coder-1.5b | qwen2.5-coder-1.5b | simple-request gate |
| "prove that sqrt 2 is irrational" | qwen3-1.7b | qwen3-0.6b | the mode's own choice |
| "explain how transformers use attention" | qwen3-4b | qwen3-1.7b | the mode's own choice |

Rehearsal transcripts with the shipped artifact: [reports/demo/](reports/demo/); an earlier one with
the first-wave artifact: [reports/demo/wave1_artifact/](reports/demo/wave1_artifact/).

Known gap: on a CPU the real time to the first token is longer than predicted for short prompts
(roughly 1.5-3x in the rehearsals), because the speed profile has no fixed per-call cost. Every model
pays it, so the choices are unaffected, but the predicted seconds are best read as a ranking.

## Models

| id | Hugging Face repo | size | role |
|---|---|---|---|
| qwen3-0.6b | unsloth/Qwen3-0.6B-GGUF (Q4_K_M) | 0.6B | fastest; the cheapest model that suffices on 57% of answerable questions |
| qwen3-1.7b | unsloth/Qwen3-1.7B-GGUF (Q4_K_M) | 1.7B | mid generalist |
| qwen2.5-coder-1.5b | Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF (Q4_K_M) | 1.5B | same size, different specialty |
| granite-4.2-3b | ibm-granite/granite-4.2-3b-GGUF (Q4_K_M) | 3B | different family; strong at arithmetic and code |
| qwen3-4b | Qwen/Qwen3-4B-GGUF (Q4_K_M) | 4B | strongest; with thinking on, the `deep` mode |

All Apache-2.0. The pool was chosen from measured complementarity: no model is best everywhere.
Granite misses fewer arithmetic and code requirements than Qwen3-4B; Qwen3-4B leads on tool calls,
summaries and classification.

## How it works

```
question ─► embed (bge-small, ONNX, CPU) ─► cluster router: graded past questions near this one
                                             → expected quality and answer length per model
                                                         │
   CPU speed profile (reference; bench rescales to here)┼─► predicted latency per model
                                                         ▼
                                     routing mode (utility) ─► chosen model ─► llama.cpp on CPU
```

* **The algorithm (cluster routing).** Training questions are grouped into 64 clusters of
  similar meaning. For each cluster and model we keep the average graded quality and answer
  length, shrunk towards the topic average when the cluster is small. A new question takes the
  estimates of its nearest clusters. Latency = measured CPU speed × predicted prompt and answer
  length. The mode then trades quality against latency.
* **Why this one.** I reviewed rule-based, topic, per-question learned (kNN, matrix factorisation,
  BERT classifiers as in RouteLLM), cascade, LLM-as-router and bandit routers
  ([docs/literature.md](docs/literature.md)). Recent benchmarks find simple predictors match
  complex ones. I implemented over a dozen router variants behind one interface; the cluster router was
  selected on validation data and pre-registered before the test sets were opened.
* **Training data.** The shipped artifact is trained on every labelled question: 24,879 from 20
  public datasets in three labelling waves (3,426 + 4,000 + 17,453), organised around a company's
  internal AI tools: developer assistant, document Q&A, summarisation, triage and extraction,
  analyst maths and tables, tool calling, drafting, general knowledge. All five models answered
  every question (the real quantised files the demo runs): 124,395 answers, graded by execution,
  exact or numeric match, the official IFEval checkers, or a validated 20B judge. The cluster count
  and shrinkage were re-tuned on the full corpus (64 clusters, shrinkage 20, as before).
* **Unfamiliar questions.** A detector measures how far a question sits from its closest labelled
  training questions, relative to how tightly those sit together. This local-density ratio was
  the best of five detectors, with AUROC 0.77 on unseen datasets. Above a threshold set so that
  a tenth of familiar questions are flagged, the clusters are not trusted: the question is
  routed by the topic table, shifted by a general difficulty measure, with Qwen3-4B's predicted
  quality counted ×1.15 as a caution premium, and marked for labelling.
  Setting the gate's `fallback` to `heavy` in `src/llm_router/build.py` sends such questions to Qwen3-4B instead.
* **High-stakes requests.** A judge-trained detector flags requests where a wrong, incomplete or late
  answer could cause serious harm: emergencies and safety incidents, security breaches, legal or
  regulatory exposure, decisions that change the company's future. A flagged request is answered as
  in accurate mode whatever mode was asked for, with a warning to have a person check it. The
  detector is a logistic regression on the router's own embedding plus hand features, trained on
  2,320 requests a Qwen3-8B judge rated twice (rubric in both orders; 95.7% agreement on high vs not),
  including 360 matched pairs of a high-stakes request and a routine look-alike on the same topic.
  Held out: AUROC 0.93 (a keyword rule: 0.66, +0.275\*\*). The threshold comes from a stated cost:
  at most 3% of ordinary requests escalated (on development data). At that threshold it catches 73%
  of high-consequence requests (83–100% per risk area on the synthetic ones, but only 36% of the 28 real
  benchmark questions the judge rated high: real stakes are subtler), escalates 2.9% of ordinary traffic and
  adds 0.8 s per request on average in balanced mode; on high-stakes requests, escalating from fast
  mode buys +0.10\*\* answer quality for 6.4 s. Requiring 90% recall instead escalates 8–10% of
  ordinary traffic ([reports/consequence/results.md](reports/consequence/results.md); the 90%-recall
  version: [results_recall90.md](reports/consequence/results_recall90.md)). In the sample file it
  escalates the data-leak request, and also the invoice extraction and the room-booking tool call
  (money amounts and actions with side effects score high): false alarms that cost time, not quality.
* **Messages with no task in them** ("i love toast", "yo", "thanks!"). The router's training data holds
  only tasks, so small talk sat far from every labelled question and was routed with caution, often to
  Qwen3-4B. A Qwen3-8B judge wrote 491 such messages and 363 look-alike real tasks; all five models
  replied and the judge graded the replies (rubric in both orders). Qwen3-0.6B replies as well as
  Qwen3-4B (+0.008, p = 0.62) and 4.5 s sooner. A detector on the router's embedding, with its threshold
  set from a stated budget (at most 1% of benchmark questions and 2% of look-alike tasks taken for small
  talk), catches 99.0% of held-out no-task messages with 3.2% false alarms on look-alikes and 0.1% on
  3,000 benchmark questions. Flagged messages go to Qwen3-0.6B in every mode but deep
  ([reports/no_task/results.md](reports/no_task/results.md)).
* **Very simple requests** ("create a list of 1 to 5 in python", "what is 12*7?", "capital of Canada?").
  The benchmark grades code by hidden unit tests, where small models often fail, so balanced mode sent
  69% of such requests to Qwen3-4B and none to the 0.6B. A judge-written round of 209 very simple and 124
  matched medium requests, all five models answering and the judge grading against a short reference,
  shows the 0.6B level with today's fast choice (−0.011, n.s.) and 0.061\*\* below balanced's, at 1.8 s
  instead of 8.2 s; it is as good or better on arithmetic and questions over a given text, and clearly
  behind on simple code (−0.23\*\* vs the 4B) and tool calls (−0.16\*\*). A detector (held out: catches
  71% of very simple requests, takes 0.4% of benchmark questions and none of the medium requests for
  simple; the O(n) palindrome task is not flagged) sends flagged requests in fast and balanced mode to
  the cheapest model within 0.05 of the best on that kind of request (0.6B for arithmetic and questions
  over a text, Qwen2.5-Coder by default, 1.7B for code): +0.030 quality (n.s.) and 3.6\*\* s faster than
  balanced on held-out requests. It passed all five checks stated before the test split was opened
  ([reports/simple_requests/results.md](reports/simple_requests/results.md)).
* **Thresholds from an accepted error rate.** Every threshold is set from a stated error budget:
  fast mode's time budget, the hallucination warning, the small-model margin, and the
  unfamiliar-question gate. Each is the least restrictive setting that meets the budget on
  validation data, then checked on held-out data
  ([reports/thresholds/results.md](reports/thresholds/results.md)).

## Results

The rival is **trained topic routing** (a classifier picks the task type, then the best model for
that type), the strong baseline used in practice. Scores are path AUC: the area under the
quality–latency curve traced by each router across operating points fixed before testing.
Significance: \* p < 0.05, \*\* p < 0.01 (paired bootstrap over questions, two-sided).

### The shipped recipe, its ablations and the baselines

**Headline: fresh test 3** ([reports/ablations_fresh3/results.md](reports/ablations_fresh3/results.md)): the
shipped recipe trained on 16,168 questions and scored on 5,731 never seen (path AUC 0.6201):

| | system | vs shipped |
|---|---|---|
| **ours** | **shipped recipe** | |
| baseline | topic routing | **−0.0038\*\*** [−0.0064, −0.0012] |
| baseline | no routing (best single model per budget) | −0.0054\*\* |
| ablation | topic table instead of clusters | −0.0036\*\* |
| ablation | unfamiliar questions sent straight to Qwen3-4B | −0.0045\*\* |
| ablation | router trained on wave 1 only / waves 1–2 | −0.0019\* / −0.0009 (n.s.) |
| ablation | unfamiliar gate flagging 20% instead of 10% | −0.0003 (n.s., not adopted) |
| ablation | ridge answer-length model instead of kNN | **+0.0021\*\*** [+0.0012, +0.0031] |

This is the strongest evidence that the router beats topic routing (the earlier second-wave fresh test,
below, gave +0.0048 with p = 0.06). The ridge length model passes the pre-stated adoption rule; its candidate
artifact is built (`runs/artifact_candidate`) but not shipped today: it is the next step. The **pre-registered scale test** on the same 5,731 questions is met
([reports/scale_test/results.md](reports/scale_test/results.md)): the pre-registered router (finer topics + neighbours)
beats topic routing by **+0.0085 [+0.0053, +0.0117]**, and by +0.0109 with ridge lengths; the shipped cluster family by
+0.0049 [+0.0026, +0.0071]. The gain grows with training data, as predicted: −0.0056 with 2,886 questions, +0.0062
with 6,886, +0.0085 with 15,628. Switching the shipped router to that family is the next step.

History, the second-wave fresh test. [reports/ablations/results.md](reports/ablations/results.md): the recipe of `src/llm_router/build.py`, trained
without the fresh test (5,405 questions), scored on its 1,584 held-out questions. Each ablation changes one part:

| | system | path AUC | vs shipped |
|---|---|---|---|
| **ours** | **shipped recipe** (clusters + kNN lengths + hallucination penalty + unfamiliar-question gate) | **0.6077** | |
| ablation | topic table instead of clusters | 0.6048 | −0.0030\* |
| ablation | unfamiliar questions sent straight to Qwen3-4B | 0.6052 | −0.0026\* |
| ablation | per-model median answer length instead of kNN | 0.6057 | −0.0021\* |
| ablation | router trained on wave 1 only | 0.6068 | −0.0010 |
| ablation | no hallucination penalty / no unfamiliar gate / no difficulty measure | 0.607–0.608 | within ±0.0006 |
| ablation | ridge answer-length model instead of kNN | 0.6100 | **+0.0023\*** (the next change) |
| baseline | topic routing | 0.6029 | −0.0048 (p = 0.06) |
| baseline | no routing (best single model per budget) | 0.6043 | −0.0034 |
| ceiling | oracle (hindsight) | 0.7779 | +0.1702\*\* |

What carries the gain: the clusters (−0.0030\* without them) and the predicted answer lengths
(−0.0021\* without kNN lengths). The hallucination penalty, the unfamiliar-question gate and the
difficulty measure change little across all speeds; they matter for the cases they target (the
penalty lowers hallucinations; the gate removes the loss on unseen datasets, below). In balanced
mode the shipped recipe matches topic routing's quality (0.542 vs 0.548, not significant) while
answering 1.6 s faster per question (\*\*). The shipped artifact applies this recipe to all 24,879
labelled questions. The third-wave raw labels, lost when a GPU box was reclaimed, were recovered from
its disk: the fresh-test-3 ablations above ran on them, and so did the pre-registered scale test
([reports/prereg_scale.md](reports/prereg_scale.md)), which was met.

### Pre-registered tests

* **Fresh held-out test (1,584 new questions, never used in development):** the cluster router
  (trained on the first wave) beats topic routing by **+0.0072 AUC (95% CI +0.0029 to +0.0113, p < 0.01)**
  ([reports/fresh_test/results.md](reports/fresh_test/results.md)). That test's pre-registered
  primary, a finer-topic + neighbours router, was **not** confirmed (+0.0030, CI −0.0037 to
  +0.0094); the cluster router was a declared secondary.
* **First locked test (479 questions):** the cluster router was +0.002 (CI −0.008 to +0.011): not
  significant on its own. The larger fresh test is the stronger evidence.
* **The shipped artifact, mode by mode, on the fresh test** ([reports/shipped/fresh/modes.md](reports/shipped/fresh/modes.md)):

  | mode | ours: quality / latency | topic routing | quality gain (95% CI) |
  |---|---|---|---|
  | fast | 0.460 / 6.3 s, **91% within budget** | 0.430 / 6.5 s, 85% within budget | +0.030\*\* [+0.013, +0.049] |
  | balanced | 0.558 / 11.1 s | 0.521 / 8.7 s | +0.036\*\* [+0.023, +0.051] (and 2.4 s slower) |
  | accurate | 0.658 / 25.4 s | 0.653 / 25.1 s | +0.005 [−0.002, +0.011] |

  Always using Qwen3-4B gives 0.657 at 25.5 s. Fast mode reaches 70% of its quality at a quarter
  of the latency; accurate mode matches it.
* **The literature's metrics, same held-out questions** ([reports/standard/fresh.md](reports/standard/fresh.md)):

  | router | AUC (ours) | APGR (RouteLLM) | CPT 80% | Gain@Best | time saved | Gap@Oracle | right when only one model can be |
  |---|---|---|---|---|---|---|---|
  | topic routing | 0.603 | 0.693 | 0.54 | +0.2% | 2.3% | 15.5% | 43% |
  | **ours** | **0.610** | **0.727** | **0.48** | **+0.8%** | **14.0%** | **15.1%** | 40% |
  | oracle | 0.778 | 1.238 | 0.03 | +20.4% | 79.2% | 0% | 100% |

* **Generalisation: does it hold up on questions it has never seen?**

  | held out from training | vs topic routing (AUC) |
  |---|---|
  | new questions from known datasets (fresh test) | +0.0072\*\* [+0.0029, +0.0113] |
  | a whole dataset (leave one out, 16 folds) | −0.0030\* [−0.0054, −0.0008] |
  | … with unfamiliar questions routed by topic + difficulty | +0.0008 [−0.0014, +0.0029] |
  | … the same with Qwen3-4B counted ×1.15 (shipped) | balanced: 0.559 at 14.9 s, against 0.554 at 14.4 s (router alone) and 0.541 at 13.8 s (topic routing) |
  | … with unfamiliar questions sent to Qwen3-4B (heavy fallback, 20% flagged) | +0.0136\*\* [+0.0072, +0.0194] |
  | a whole use case (leave one out, first test) | −0.007 overall (−0.032 to +0.011) |
  | 7 public datasets never used, router alone (pre-registered: **hurts**) | −0.0273\*\* [−0.0342, −0.0218] |
  | … the shipped system, with the unfamiliar-question gate | −0.0139\*\* (without the gate −0.046: the gate recovers 70%) |
  | … with the gate flagging 20% of familiar questions instead of 10% | −0.0064 (the next change: +0.0076\*\* here, +0.0011 in distribution) |

  Out of distribution ([reports/ood_test/results.md](reports/ood_test/results.md), pre-registered;
  [reports/ablations_ood/results.md](reports/ablations_ood/results.md), the shipped system part by part):
  on seven public datasets never used anywhere, learned routing loses to topic routing. Most of
  the loss is the kNN answer-length predictor (with the same length model on both sides the
  clusters lose only −0.008), and the unfamiliar-question gate is what keeps the shipped system
  close: switching it off costs −0.032\*\*. On new kinds of questions, topic routing is the safer
  choice; the gate is the mechanism that hands them to it, and a stricter gate would hand over more.
  The shipped gate flags questions above the threshold that marks 10% of familiar questions. On
  familiar questions it is neutral: 0.577 at 12.0 s, against 0.575 at 11.8 s without it. The
  all-speeds AUC of the ×1.15 variant reads −0.004 because the weight also pushes the 4B at the
  fast end of the curve; the per-mode numbers above are the fair comparison. All numbers use the
  shipped CPU speed profile. On a machine where the small models are relatively slower, the
  ranking shifts: with the research server's own profile the router alone is +0.0009 against
  topic routing on unseen datasets ([reports/remote/results_boxC_profile.md](reports/remote/results_boxC_profile.md)).
  The learned gain is an in-distribution gain: the k-means clusters force a new kind of question
  into the nearest existing cluster. The unfamiliar-question gate removes the loss
  ([reports/remote/results.md](reports/remote/results.md), detectors in
  [reports/remote/detectors.md](reports/remote/detectors.md), literature in
  [docs/literature_ood.md](docs/literature_ood.md)). The difficulty measure itself adds nothing
  measurable: it shifts every model's chances by about the same amount.
* **Against RouteLLM** on its own setting (strong vs weak model, development cross-validation):
  RouteLLM's released BERT 0.49 APGR, retrained BERT 0.57, matrix factorisation 0.56, topic routing
  0.58, our finer-topic + neighbours router 0.60 ([reports/standard/routellm.md](reports/standard/routellm.md)).
* **Headroom:** a per-question oracle reaches 0.77 AUC against 0.59 for topic routing (development data). Most of what a
  router can learn here is answer length (latency); which model answers correctly varies from
  question to question in ways neighbours barely predict.

### How to read the metrics

* **Quality**: the average grade per answer, from 0 to 1 (1 = the code ran, the number matched, the call was right).
* **Latency**: seconds per answer on a laptop CPU (measured model speed × answer length).
* **AUC**: a router's average quality over every speed budget between the fastest model (4 s) and the
  slowest (36 s). +0.0072 means about 7 more correct answers per 1,000 questions at the same speed.
* **95% interval**: the gain recomputed on 2,000 resamples of the test questions. If the whole interval
  is above zero, the gain is not luck.
* **Compared with the cheapest correct model (hindsight)**: for each question, the *target* is the
  cheapest model that answered it correctly. A perfect router picks it every time. Example with a small
  model (4 s) and a big one (25 s):

  | question | small | big | target |
  |---|---|---|---|
  | Q1 | ✔ | ✔ | small: 1 point, 4 s |
  | Q2 | ✗ | ✔ | big: 1 point, 25 s |
  | Q3 | ✗ | ✔ | big: 1 point, 25 s |
  | Q4 | ✗ | ✗ | nobody right: cheapest, 0 points, 4 s |

  The target averages 0.75 points in 14.5 s. "Always big" also gets 0.75 points, so
  quality ÷ target = 1.00, but in 25 s, so time ÷ target = 1.72. "Always small" gets
  0.25 ÷ 0.75 = 0.33 in 4 ÷ 14.5 = 0.28 of the time. Only a perfect router scores 1 on both. On the
  fresh test the target scores 0.79 in 8.7 s; fast mode reaches 58% of that quality in 0.73× the time,
  and accurate mode 83% in 2.9× the time ([reports/shipped/fresh/ratios.md](reports/shipped/fresh/ratios.md)).

### Where it fails, and what fixes each part

[reports/error_analysis/findings.md](reports/error_analysis/findings.md):

* 21% of questions no model answers: a pool limit, not a routing one.
* 10% are avoidable misses, where a model that was no slower would have succeeded.
* MMLU (23% of the lost value) and text-to-SQL (13%) do not improve with more training data.
  Banking77 triage, ARC, FinQA, HotpotQA and SQuAD v2 do, so that is where to collect labels.
* Hallucination, wherever the task can check it ([reports/hallucination/results.md](reports/hallucination/results.md)):
  Qwen3-4B and Granite 16–17%, the three small models 23%. Closed-book trivia is 72–88% confabulation.
  A hallucination penalty in the router cuts fast mode's rate from 21.2% to 19.7% at no quality cost.
  Most hallucinations need abstention or retrieval, not a different routing choice.
* Broken outputs (cut off, no parseable function call, invalid JSON) hit 3% of chosen answers. A
  strict output check that retries on the next-best model adds +0.011 quality (CI +0.005 to +0.017)
  for 0.4 s more per answer.

### What did not work (kept in, with numbers)

* **Answer-space router with a density feature** (questions mapped by their reference answers;
  sparse regions sent to bigger models): pre-registered and failed, −0.0075 vs topic routing.
  Sparse questions do not need bigger models more than dense ones.
* **Adding the 3 most similar solved examples to the prompt:** no quality gain for any model
  (−0.006 to +0.012 overall); only at similarity ≥ 0.90 a small gain, while CPU latency doubles.
* **Cascades** (try small, escalate when unsure): −0.10 AUC: every escalation pays for two answers.
* **An LLM as router** (Qwen3-1.7B or 4B asked which model should answer, or how hard the question is;
  [reports/llm_router/results.md](reports/llm_router/results.md)). Asking it to name a model is worse than
  not routing (−0.024). Its best variant, a difficulty rating on top of topic routing, gains +0.006 but
  stays below the cluster router. Its own 5–9 s per question on a CPU (13–22 s for the 4B) makes every
  variant lose clearly (−0.035 to −0.17). It names Qwen3-4B 71% of the time and almost never the 0.6B.
* **Embedding spaces tuned to model success, LLM-written question cards, a larger embedder:**
  none significantly better than the plain embedding.
* **A short-prompt rule** (at most N words or tokens → Qwen3-0.6B;
  [reports/short_prompt_rule/results.md](reports/short_prompt_rule/results.md)). Short is not easy: on
  every labelled question the 0.6B is 0.11–0.17 below balanced's choice at every threshold from 1 to 12
  words and 4 to 40 tokens (\*\* from 5 words), and on short trivia −0.25\*\*, since recalling facts needs a
  larger model. No threshold met the requirement stated before looking, so the rule ships switched off
  (one `rules.short_prompt` entry in `router.json` turns it on).
* **Difficulty models from Hugging Face** (12 scorers: NVIDIA prompt complexity, Tamarillo ×3, Laya ×2,
  Raya, Gramli 8B, BCN001, ilya-kolchinsky, scombat, Horizon-Labs;
  [reports/difficulty_models/results.md](reports/difficulty_models/results.md)). None tells within a
  topic when the 0.6B is enough (within-dataset AUROC 0.45–0.59, against 0.63 for our embedding
  difficulty head and 0.66 for the 0.6B's own confidence after answering), and none adds to the router
  on the fresh test; on unseen datasets two of them hurt (−0.016\*\*, −0.012\*\*).
* **Answering with Qwen3-0.6B first and keeping its answer when it is confident** (speculative cascade;
  [reports/speculative/](reports/speculative/)): its confidence tells right from wrong with AUROC 0.68, but at
  matched speed it only equals the router on the fresh test and loses on unseen datasets.

**Known gaps from the last demo runs:** (1) a bare unknown term such as "taverna" is answered rather than
questioned: before the simple-request gate it went to Qwen3-4B because the router predicted a quality gap (it was
not flagged as unfamiliar), and the 4B made up an answer ("Taverna is a data integration platform…") that the answer
checks passed; it now goes to the coder model, and the risk of a made-up answer remains. Next: a "short unknown
term → ask what is meant" path. (2) The simple-request gate flags short out-of-distribution inputs at P ≈ 100%
("taverna", "toaster oven"), so the demo sends them to qwen2.5-coder-1.5b even at the stricter 0.985 threshold (which
no longer takes "explain how transformers use attention" or "capital of Canada?" for simple). The detector was checked on benchmark questions (0.4% false
alarms) and matched medium requests (0/17), not on real chat traffic; the real-conversations round below is the start of that check. (3) A quality guard on the simple-request gate (never a model predicted more than 0.10 below the best) would keep
"taverna" and "toaster oven" on balanced's choice, but "capital of Canada?" still went to Qwen3-4B under it; the guard
is in the code, off (`simple.json` "max_gap"). The per-doubling price of waiting was withdrawn: it cost −0.011\*\* on the
never-used datasets and lost the leave-one-dataset-out re-selection
([reports/balanced_tradeoff/decision.md](reports/balanced_tradeoff/decision.md)). (The demo's first-letter glitch, a stray ESC
from the Windows terminal after Enter, is fixed: the CLI strips it.)

**Finished last (exploratory):**

* **A probe inside Qwen3-0.6B** ([reports/hidden_probe/results.md](reports/hidden_probe/results.md)). A logistic probe
  on its layer-16 activations, read before it answers, predicts whether it will be right with AUROC 0.71 on the fresh
  test and on the never-used datasets (+0.09\*\* over the embedding classifier). It is the best difficulty signal found,
  but at a quality loss of at most 0.01 it moves only 2% more questions to the 0.6B, so it is not wired in. Asking the
  0.6B "can you answer this?" does not work (it says yes to almost everything: AUROC 0.53 and 0.37), and neither does
  similarity to an "easy prompt" anchor (0.42–0.56).
* **Real conversations** ([reports/conversations/results.md](reports/conversations/results.md)): 590 real first
  messages from OpenAssistant and WildChat, answered by all five models and graded by a Qwen3-8B judge.

  | | quality | seconds |
  |---|---|---|
  | Qwen3-0.6B | 0.610 | 5.6 |
  | Qwen2.5-Coder 1.5B | 0.596 | 15.6 |
  | Qwen3-1.7B | 0.677 | 20.0 |
  | Qwen3-4B | 0.859 | 26.1 |
  | Granite 3B | 0.854 | 34.6 |
  | **balanced (shipped)** | **0.798** | **21.1** |
  | fast (shipped) | 0.687 | 17.4 |

  On real messages the 4B's share is earned: balanced sends 58% of them to it, and always using the 4B is
  +0.061\*\* for 5 s more. Granite, from another model family, scores the same as the 4B, so this is not the
  judge favouring its own family. Pushing more traffic to the small models costs quality quickly.
* **Which model answers, per mode** ([reports/mode_mix/results.md](reports/mode_mix/results.md)), with every gate on:

  | messages | mode | 0.6B | 1.7B | 4B | coder | Granite |
  |---|---|---|---|---|---|---|
  | real conversations (590) | fast | 15% | 60% | 7% | 17% | 1% |
  | | balanced | 9% | 17% | 61% | 13% | 0% |
  | benchmark, 25 per dataset (500) | fast | 39% | 32% | 15% | 12% | 2% |
  | | balanced | 15% | 40% | 24% | 8% | 14% |
  | small talk (118) | balanced | 86% | 3% | 11% | 0% | 0% |
  | very simple requests (307) | balanced | 2% | 9% | 29% | 60% | 0% |
  | medium requests (195) | balanced | 0% | 29% | 68% | 4% | 0% |

  Accurate mode sends 93–100% of tasks to the 4B; deep mode splits them between the 4B and Granite.
* **Calibrating the quality–time trade-off:** a survey of how routers and user studies set it,
  [docs/tradeoff_calibration.md](docs/tradeoff_calibration.md).

Full gap analysis against the routing literature: [docs/gap_analysis.md](docs/gap_analysis.md).

## Production

[docs/production_design.md](docs/production_design.md) has the architecture diagram and the plan:

* **Serving and load balancing:** one autoscaled pool per model (continuous batching), least-outstanding-
  tokens balancing with prefix-cache affinity, and load-aware routing. The router's latency estimate
  becomes live (queue wait and current speed), so a saturated pool loses traffic to the next-best model.
* **Tools:** native tool calls with constrained JSON, a registry, validation before execution,
  sandboxing, and human confirmation for writes.
* **Robustness by layer:** input guard, router fallback, retries and circuit breakers, the answer checks
  and hallucination warning, and graceful degradation.
* **Monitoring per tool and mode:** latency against each mode's promise, predicted ÷ real latency,
  load, a judged sample, check-failure and warning rates, drift.
* **Conversations and context:** every turn is routed, with escalation only on evidence (a failed check,
  a rephrase, a thumbs down). Switching models mid-conversation costs a re-read of the history: 2,000
  tokens take Qwen3-4B 93 s on a CPU and about 1 s on a GPU. So on CPU the router stays with the current
  model and hands over a summary when it must switch. Each model gets a token budget; old turns are
  summarised and knowledge questions get retrieval.
* **Learning from production:** logging with consent and redaction, implicit signals, a judged sample,
  active labelling where routers disagree, and a small exploration rate so new routers can be evaluated
  offline on real traffic.
* **Cost and security:** cost per correct answer (fast 13.7 s, accurate 38.6 s of CPU), team budgets
  that step the mode down, injection, leakage and tool-abuse flags, and signed model files.
* **Rollout:** shadow → canary → all tools behind a weekly evaluation gate → continuous learning.

## Reproducing the research

The research steps run on a GPU box (AWS spot instances) and are resumable after preemption.

```bash
scripts/remote.sh push                                   # from the workstation
bash scripts/gpu_setup.sh                                # on a bare box: NVIDIA driver + container toolkit
bash scripts/bootstrap_remote.sh                         # env + llama.cpp (CUDA)
python -m llm_router.data.build_benchmark                # data/benchmark.jsonl
python scripts/download_models.py && python scripts/download_models.py --judges --max-vram-gb 15
bash scripts/label_all.sh data/benchmark.jsonl           # every model answers every prompt (graded)
python scripts/run_experiments.py --stage dev            # choices made on development data only
python scripts/run_experiments.py --stage test           # after reports/prereg.md is committed
python scripts/fresh_test.py --candidate fine_resid_knn  # second held-out test (reports/prereg_fresh.md)
python scripts/heldout_test.py scale                     # fresh test 3 (reports/prereg_scale.md)
python scripts/build_artifact.py                         # the shipped artifact, from every labelled question
python scripts/ablations.py                              # the ablation appendix (reports/ablations/)
```

Protocol: rivals get the same data, tuning budget and decision rule; claims are written down and
committed before a test set is opened; curves use only operating points fixed before testing; paired
bootstrap intervals; a shuffled-label control must show no gain.

## Repository map

```
src/llm_router/
  serve/          the demo: cli.py (commands, output), engine.py (one question -> decision), runner.py (generation),
                  timing.py (relative / absolute timing, `bench` calibration), checks.py (reference-free answer checks)
  system.py       the shipped routing system as one vectorised object: router + hallucination penalty +
                  unfamiliar-question gate + high-stakes gate (the demo and every evaluation use it)
  build.py        the artifact recipe (ArtifactBuilder); corpus.py: the three labelled waves
  routers/        every router family that was compared (cluster, topic, kNN, MF, MLP, LLM-as-router, RouteLLM, ...)
  policy.py       routing modes; modes_fit.py fits them on validation data
  eval/           curves, path AUC, bootstrap, literature metrics, routing ratios
  novelty.py, hallucination.py   the unfamiliar-question score and the automatic hallucination label
  data/, labelling/, judge.py    benchmark builder, graders, labelling, judge
artifacts/router/ the shipped artifact (built by scripts/build_artifact.py)
scripts/          entry points, indexed in scripts/README.md
configs/          models and arms, datasets, use-case exemplars
docs/             literature review, gap analysis, production design, submission checklist
reports/          pre-registrations, results, ablations, demo transcripts
samples/          sample input file;  tests/  unit tests (pytest)
```
