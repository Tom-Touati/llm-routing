# From prototype to production

The prototype routes on one laptop. Production means many internal tools, many users at once, a fleet of
models on shared GPUs, tools that act on real systems, and nobody watching each answer. This document covers
serving and load balancing, tool use, robustness, monitoring, and the rollout. Every design choice that the
prototype measured cites the measurement.

## Priorities and assumptions

1. **Answer quality and safety come first.** A cheaper route that gives wrong answers costs more than the
   compute it saves. Every mode is held to a measured promise, and the router falls back to topic routing
   when a question looks unlike its training data (the OOD guard).
2. **Latency and cost come second.** They are per-tool service levels, not one global target. A chat tool
   needs fast first tokens; a nightly report generator can afford `deep`.
3. **Decisions must be explainable and auditable.** Every routing decision is logged with its inputs:
   predicted quality, latency and hallucination risk per model, the mode, the reason, the model versions.
4. **Assumptions:**
   - Many internal tools share one gateway; traffic is bursty (office hours, batch jobs at night).
   - Some data is confidential and must stay on approved models.
   - The model fleet changes monthly.
   - Ground-truth labels are scarce in production, so quality signals are sampled and noisy.

## Architecture

```mermaid
flowchart LR
  T["Internal tools<br/>chat · IDE · ticket triage · BI · agents"] -->|"API + tool id, mode,<br/>data class, budget"| IN
  subgraph GW["Gateway"]
    direction TB
    IN["Input guard<br/>auth · rate limits · size limits<br/>PII by data class · injection screen"] --> P["Policy<br/>data class → allowed models<br/>per-tool mode, budgets, priority"]
    P --> R["Router (stateless, < 20 ms)<br/>quality + length + hallucination risk<br/>× LIVE latency per pool → mode<br/>OOD guard → topic routing"]
    R --> OUT["Answer checks<br/>format · grounding · schema<br/>retry next-best once · risk warning"]
  end
  R --> LB["Load balancer per model pool<br/>least outstanding tokens<br/>prefix-cache affinity · hedging"]
  LB --> S["Serving pools<br/>vLLM / llama.cpp, continuous batching<br/>autoscaled on queue depth"]
  S <--> TX["Tool executor<br/>registry · schema-validated calls<br/>sandbox · read-only by default"]
  S --> OUT
  OUT -->|"answer + model + warning"| T
  S -. "queue depth, tokens/s, TTFT" .-> R
  GW -. "decision, latency, checks, risk" .-> M[("Telemetry")]
  S -. "GPU, errors, saturation" .-> M
  M --> D["Dashboards · SLO alerts<br/>drift · judge samples"]
  M --> O["Offline loop<br/>active labelling · retrain"]
  O --> G{"Eval gate<br/>beats topic routing<br/>no use-case or<br/>hallucination regression"}
  G -->|"pass"| C["Shadow → canary → all"]
  C --> R
```

## Serving and load balancing

**Engines.** Small models run on GPU servers with continuous batching and paged KV caches (vLLM, or
llama.cpp server as in the labelling runs here). One A10G served Qwen2.5-Coder-1.5B at about 11 prompts
a second and Qwen3-4B at about 5, with 64 parallel slots. The tiniest models can also run on a CPU tier
for overflow.

**One pool per model, each with its own replicas.**
- Autoscale on queue depth and tokens per second, not on CPU or GPU utilisation, which saturates early
  with batching.
- Keep a warm minimum per pool. A model load takes 1–2.5 s on a laptop CPU and tens of seconds on a fresh
  GPU node, so scale-to-zero only suits rarely used models.
- Small models share GPUs: several replicas per GPU, or MIG partitions.

**Load balancing inside a pool.**
- Least outstanding tokens, not round-robin: requests vary 100× in length.
- Prefix-cache affinity: requests that share a system prompt or tool schemas go to the same replica, so
  the prompt is not re-read. This matters most for tool calls, whose schemas run to thousands of tokens.
- Health checks, and draining before a deploy.

**Load-aware routing.** This is where routing and load balancing meet.
- The router's latency estimate is **live**: queue wait plus answer length ÷ the pool's current tokens per
  second, plus time to first token.
- When a pool saturates, its predicted latency rises, and the mode's trade-off moves traffic to the
  next-best model automatically. No separate overflow rule is needed.
- In the prototype the latency estimate is the weakest part: real times ran 1.2–2.6× the prediction when
  the CPU was shared. Live signals fix exactly that.

**Admission control.**
- Priority classes: interactive `fast` and `balanced` ahead of batch `deep`; batch work is shed first.
- Per-tenant token budgets and per-mode timeouts.
- Hedged requests for `fast` mode: if the answer has not started by the p90 time to first token, send the
  question to the next-best pool and keep the first answer.
- Per-model token limits: Granite and the coder hit the limit on 23% of drafting answers in the error analysis.

**Capacity planning.** Capacity per replica comes from the measured tokens per second; demand per tool and
mode comes from traffic logs, which give the replica count. Re-measure after every engine or quantisation
change, as `llm-router bench` does for a laptop.

## Tools

The prototype's tool test only checks that a model *writes* the right call: schemas in the prompt, a JSON
call out, graded on names and arguments. Production tool use needs more.

- **Native tool calling with constrained decoding.** Pass schemas through the chat template's `tools`
  field and force the output to match the JSON schema with a grammar. This removes the "no parseable call"
  failures, 11–20% of xLAM answers for several models.
- **A tool registry.** Each tool has a schema, an owner, permission scopes, a side-effect class (read or
  write), a timeout, a rate limit, and idempotency keys for writes.
- **Validate before executing.** The prototype's answer checks already reject a function that was not
  offered, an argument the schema lacks, and a table or column that does not exist. In production the
  executor rejects or repairs the call: one retry with the error message, then the next-best model.
- **Sandboxed execution.**
  - code: a container without network access;
  - SQL: a read-only replica with a statement timeout;
  - HTTP: allow-listed hosts only.
  - Anything that writes needs a human confirmation in interactive tools.
- **Tool output is data, not instructions.** Screen it for prompt injection before it reaches the model.
- **Route each agent step.** Planning a call and summarising its result are different tasks. Every model
  here picks the wrong function on 21–36% of BFCL questions, so tool planning goes to a model trained for
  function calling, and a small model can summarise the result. Agent loops get a step budget and a
  repeated-call detector.
- **Evaluate executed, multi-turn tasks.** Use BFCL multi-turn and irrelevance sets (does the model
  abstain when no tool fits?) and measure task completion, not call syntax.

## Robustness

**Inputs.**
- Size limits.
- PII detection and redaction according to the data class.
- A prompt-injection screen.
- Language detection: the router is trained on English, and other languages go to the OOD guard.

**Router.**
- The OOD guard falls back to topic routing.
- A router outage falls back to a static per-tool default model.
- Artifacts are versioned and immutable, with one-command rollback.

**Model calls.**
- Timeouts per mode.
- A transient error retries once on the next-best model.
- Circuit breakers per pool.
- Hedging in `fast` mode.

**Answers**, measured on the fresh test:
- **Reference-free checks with one retry.** Empty, cut off, not one of the listed options, not in the
  passage, invalid JSON, an invented function, argument, table or column, a syntax error. Result:
  +0.016 quality for 0.6 s more in balanced mode; 13% false alarms.
- **Hallucination risk.** The router predicts each model's risk per question:
  - in balanced mode it subtracts the risk (+0.017 quality, −0.9 hallucination points, 1.1 s more);
  - it warns on the riskiest tenth of answers: 60% of warned answers were hallucinations, against 13%
    of the rest.
- **Abstention, per tool.** Declining the riskiest 10% would avoid 36–52% of hallucinations and raise
  accuracy on the rest. In production this is a policy per tool: decline, warn, or retrieve.

**Graceful degradation under load or partial outage:** `deep` → `accurate` → `balanced` → `fast` →
static default, announced in the response metadata.

**Tests.**
- Load tests at 2× peak.
- Chaos tests that kill a pool or slow one down.
- A replay of logged traffic before each release.

## Monitoring in production

Per tool and per mode, with service-level objectives and error budgets:

| area | metric | why | alert when |
|---|---|---|---|
| Latency | p50 / p95 end-to-end and time to first token; share within the mode's promise | the modes are promises (fast: 90% within 11.8 s) | promise missed for 15 min |
| Latency model | predicted ÷ realised latency | the weakest prediction in the prototype | median ratio leaves 0.8–1.25 |
| Load | queue depth, tokens/s, KV-cache use, shed requests per pool | saturation shows up here first | queue wait > 2 s p95 |
| Reliability | error and timeout rate, circuit-breaker opens, retries, fallbacks to the static default | | error rate > 1% |
| Routing | model mix, OOD-guard rate, router latency, agreement with topic routing | a shift in model mix or OOD rate means drift | model mix moves > 10 points in a week |
| Quality | judge score on a 1–2% sample (calibrated against human review each quarter), task success (tool executed, code compiled, ticket resolved), user feedback | the label the router learns from | sampled score drops by more than its CI |
| Answer checks | check failure rate and retry rate per model | expected about 4% in balanced mode | doubles |
| Hallucination | warning rate (expected about 13% in balanced), grounding-check failures, abstentions | rises before users notice wrong answers | warning rate +5 points |
| Conversations | rephrase rate, escalations and model switches per conversation, turns to resolution | live signals of a wrong routing choice | rephrase rate +3 points |
| Cost | GPU-seconds and tokens per tool and mode; cost per correct answer | budget per team | above budget, or +50% vs the same hour last week |
| Security | injection and jailbreak flags, PII and secret detections, tool calls outside scope, model-mix shifts per user | attacks show up as spikes | any spike over baseline |
| Drift | similarity of new questions to the training set (share below 0.75), topic mix | the router only knows its training distribution | share of unfamiliar questions doubles |

Each drift alert triggers active labelling of the new kind of question. Every metric is logged with the
router and model versions, so a regression can be traced to a release.

## Conversations: evaluating every turn and switching models

The prototype routes single questions. Real use is multi-turn, so the router decides per turn, from signals
it observes live.

**Signals evaluated in real time, every turn, at no extra model call:**
- the answer checks and the hallucination-risk warning (already in the demo);
- the user rephrasing or repeating the question: high embedding similarity to their previous turn;
- explicit dissatisfaction ("that's wrong", "no"), thumbs down, an abandoned answer;
- tool errors, or code that fails to run;
- the conversation drifting to a new topic: the new turn is far from the conversation so far.

**Adapting the model.** Each turn is routed with the conversation as context. A failed turn, or a
dissatisfaction signal, raises the bar: the next turn goes to a stronger model or a stricter mode. This is
escalation on evidence, not on every turn. A blanket cascade cost −0.10 AUC here, while a check-triggered
retry gained +0.016 for 0.6 s.

**The cost of switching.** A model that joins mid-conversation must first re-read the whole history. The
model already in use keeps it in its KV cache and only reads the new turn. Measured CPU prefill speed
(4 threads):

| history to re-read | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B | Granite-3B |
|---|---|---|---|---|
| 500 tokens | 7 s | 10 s | 23 s | 24 s |
| 2,000 tokens | 26 s | 40 s | 93 s | 97 s |
| 8,000 tokens | 105 s | 160 s | 373 s | 390 s |

On a GPU server the same re-read takes about a second, so the switching policy depends on where models run:
- **On laptops or CPU:** stay on the same model by default. Switch only on an escalation signal, and pass the
  new model a short summary (a few hundred tokens) instead of the full history.
- **On GPUs:** switch freely per turn, but use hysteresis (switch only when the predicted gain clears a
  margin), so the conversation does not flip-flop between models. Keep sessions sticky to a replica so
  prefix caching works.
- **Either way:** the switch cost goes into the router's latency estimate as history tokens ÷ prefill speed.
  The router then weighs it like any other latency.

**Handover between model families.** Chat templates and tokenizers differ, so the gateway keeps the
conversation in a neutral format and renders it per model. Tool-call history is replayed as plain messages
when the new model has a different tool format. The response metadata names the model for every turn, so
the user and the logs can see the switch.

## Context management

- **Budget per model.** Each model has its own context window and its own prefill speed, so history,
  retrieved documents and tool schemas are trimmed to a per-model token budget before routing. The
  router's latency estimate counts them.
- **Compaction.** When a conversation exceeds its budget, older turns are summarised by a small model.
  Pinned facts are kept verbatim: the user's goal, constraints, IDs, decisions. The summary is versioned
  with the conversation.
- **Retrieval instead of recall.** On closed-book questions the small models confabulate 72–88% of the
  time, so knowledge questions get retrieved passages. Retrieval also feeds the grounding check (the
  answer's words must appear in the passages).
- **Tool schemas are context too.** Send only the tools relevant to the request (retrieved by embedding),
  not the whole registry. Long schema lists slow every prefill and raise the wrong-function rate.
- **Caching:**
  - prefix caching for system prompts and tool schemas;
  - an exact-match response cache for repeated questions;
  - a semantic cache only for read-only, non-personal questions, with a high similarity threshold.

## Learning from production data

**What gets logged, per turn.** The question, the conversation context hash, the routing inputs and
decision (predicted quality, latency and risk per model, the mode), the answer, checks, retries, real
latency, tool calls and results, and every feedback signal. Each record carries the router and model
versions and the data class.

**Consent and privacy first.**
- Logging follows each tool's data class: confidential tools log hashes and metrics, not text.
- PII is redacted before storage. Retention limits and deletion on request apply to logs and to every
  dataset built from them.

**Turning traffic into labels.** Most traffic has no ground truth, so labels come from several sources:
- **Implicit signals:** a rephrase, a thumbs down, an abandoned answer, a failed tool call or test. These
  are noisy, so they are used as weights, not as truth.
- **Judge sampling:** 1–2% of turns, judged by a large model with a rubric calibrated against human
  review each quarter.
- **Active labelling:** answers from several models on the questions where routers disagree, where
  drift detection flags unfamiliar questions, or where the hallucination risk is high. This is where a
  label is worth the most: more data helped banking triage and reading QA, not MMLU or SQL.
- **Counterfactual logging:** a small exploration rate (a few % of low-stakes traffic sent to a random
  allowed model), with the propensity logged. A new router can then be evaluated offline on logged
  traffic with inverse-propensity weighting before it ever serves.

**Dataset hygiene.**
- Deduplicate against the frozen benchmark (cosine 0.95, as in every test here) so training never sees
  test questions.
- Split by time, so evaluation is always on newer traffic than training.
- Keep the frozen benchmark plus a rolling fresh sample as the release gate.

## Cost monitoring

The prototype measures cost as CPU seconds. In production, cost is GPU-seconds and tokens per model,
priced per pool, attributed per tool, team and mode.

- **Cost per correct answer** is the metric that matters, not cost per call. On the fresh test, in CPU
  seconds per correct answer:

  | always Qwen3-0.6B | fast | balanced | accurate | always Qwen3-4B | always Granite |
  |---|---|---|---|---|---|
  | 10.1 | 13.7 | 19.9 | 38.6 | 38.8 | 62.7 |

  Pair it with a quality floor per tool, or the cheapest model always looks best.
- **Budgets per team, enforced at the gateway.** As a team nears its budget, its default mode steps down
  (`accurate` → `balanced` → `fast`), with a notice. It is never silently cut off.
- **Anomaly alerts:** cost per hour against the same hour last week, by tool; a sudden rise in tokens per
  request (prompt bloat, runaway agent loops); retries and hedged requests as a share of cost.
- **Chargeback reports** per team. Unit economics include retrieval, tools and judging, not just
  generation.

## Security flagging

Each detection is logged, counted per tool, and alerted when it spikes.

- **Prompt injection and jailbreaks:** a classifier on inputs and on tool outputs and retrieved documents,
  which carry indirect injection. Flagged content is quoted as data, and the turn is routed to a
  stricter policy.
- **Data leakage:**
  - PII and secrets (keys, tokens) are detected in inputs and outputs;
  - confidential data classes never reach models outside their allow-list, because policy runs before
    routing;
  - outputs are scanned for secrets before display.
- **Tool abuse:** calls outside a tool's scope, unusual targets, unusually many write calls, data
  exfiltration patterns (large reads followed by an outbound call). Writes need confirmation.
- **Abuse of the router:** prompts crafted to force the most expensive model, caught by budgets and by
  unusual model-mix shifts per user.
- **Supply chain:** model files are pinned by hash and signed, router artifacts are versioned and
  immutable, and serving images are scanned.
- **Audit:** every decision, flag and override is kept, for investigations and model-risk reviews.

## More to plan for

- **User control.** Users or tools may override the mode or pin a model; overrides are logged and become
  labels.
- **Distillation from traffic.** Where the router keeps sending a frequent kind of question to a big model,
  fine-tune a small model on the big model's verified answers. The router then learns to use it.
  Routing data shows where distillation pays.
- **Speculative decoding.** A small model drafts and the big model verifies, which makes the big model
  cheaper on long answers. It changes the latency estimates the router uses.
- **Model lifecycle.**
  - Onboarding needs at least 200 labelled questions (the onboarding experiment).
  - Deprecation is announced, with traffic drained via the router.
  - Tools can pin model versions for reproducibility.
- **Experimentation.** A/B tests with sequential statistics and guardrail metrics (hallucination warnings,
  check failures, cost), plus offline replay and inverse-propensity evaluation before any A/B test.
- **Multi-tenancy and fairness.** Per-tenant quotas and priority classes. Quality monitored per language
  and per user group, not only overall.
- **Human review queues.** Warned or declined answers in high-stakes tools go to a reviewer. Their verdicts
  become labels.
- **Resilience beyond a pool:** a second region, a degraded CPU-only mode with small models, and a
  documented incident runbook.
- **Compliance:** retention limits, deletion on request, model cards per model and per router release,
  and an evaluation record per release.
- **Energy:** report energy per correct answer next to cost. Routing to small models is the largest lever.

## Stages

| Stage | What ships | Exit criterion |
|---|---|---|
| 0. Prototype (this repo) | Offline-labelled router, CLI, measured modes, answer checks, hallucination risk | Beats the strongest basic router on held-out data with confidence intervals |
| 1. Shadow | Router runs beside the current default and logs what it *would* pick; the judge samples both answers | Win rate, latency savings and hallucination rate on real traffic match the offline numbers |
| 2. Canary | Router serves 5–10% of traffic for 1–2 tools; live latency; automatic rollback on SLO or quality alerts | No regression in quality proxies, hallucination warnings or SLOs at the target savings |
| 3. General availability | All tools; per-tool modes, budgets and abstention policies; the policy engine enforces data classes; tool executor | Weekly evaluation gate in CI; dashboards and alerts above; on-call runbook |
| 4. Continuous learning | Small exploration rate (contextual bandit) and active labelling of disagreements and drift; periodic retraining | Each new model onboarded with at least 200 labels (the onboarding experiment); releases gated on the frozen benchmark plus fresh traffic |

## Governance

- Data-class policies run *before* routing.
- Audit logs keep every routing decision, check and retry.
- Evaluation results double as model-risk documentation.
- Prompts and outputs follow the same retention rules as the tools that produced them.

## Failure modes designed for

- **Router outage:** a static per-tool default.
- **Model pool outage or saturation:** circuit breakers, plus load-aware routing to the next-best model.
- **Adversarial prompts that push work onto expensive models:** budgets and priority classes.
- **Feedback loops,** where routing decides which labels you get: a small exploration rate, plus logged
  propensities.
- **Tool misuse:** schema validation, sandboxing, read-only defaults, human confirmation for writes.

## Trade-offs we chose deliberately

* **Predictive routing, not a cascade.** Predicting before generation adds milliseconds. A cascade adds a
  whole small-model answer for every escalated question: −0.10 AUC in the prototype.
* **No LLM as router.** On a CPU, asking a 1.7B model to route costs 5–9 s, more than answering with the
  0.6B, and it was no better than the cluster router before counting that cost.
* **Simple predictors (clusters, kNN, logistic).** They retrain in seconds, explain their decisions, and
  more complex ones did not win at this data size.
* **One predictor, several modes.** Product teams choose a point on the quality-latency curve without
  retraining anything. Each mode's promise is checked on held-out data and monitored in production.
