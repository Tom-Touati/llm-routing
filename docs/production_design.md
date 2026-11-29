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
| Cost | GPU-seconds and tokens per tool and mode | budget per team | above budget |
| Drift | similarity of new questions to the training set (share below 0.75), topic mix | the router only knows its training distribution | share of unfamiliar questions doubles |

Each drift alert triggers active labelling of the new kind of question. Every metric is logged with the
router and model versions, so a regression can be traced to a release.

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
