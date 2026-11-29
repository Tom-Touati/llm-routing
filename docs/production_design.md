# From prototype to production

## Priorities and assumptions

1. **Answer quality and safety come first.** A cheaper route that gives wrong answers costs more
   than the compute it saves. That is why every mode is held to a measured promise, and why the
   router falls back to the safe default when unsure (the OOD guard).
2. **Latency and cost come second.** They are per-tool service levels, not one global target. A
   chat tool needs fast first tokens; a nightly report generator can afford `deep`.
3. **Decisions must be explainable and auditable.** Every routing decision is logged with its
   inputs: predicted quality and latency per arm, the mode, the reason and the model version.
4. **Assumptions:**
   - Many internal tools share one gateway.
   - Some data is confidential and must stay on approved models.
   - The model fleet changes monthly.
   - Ground-truth labels are scarce in production, so quality signals are sampled and noisy.

## Architecture

```mermaid
flowchart LR
  T["Internal tools<br/>chat · IDE plug-in · ticket triage · BI assistant · agents"] -->|"OpenAI-compatible API<br/>+ tool id, mode, data class, budget"| GW
  subgraph GW["LLM gateway"]
    direction TB
    A["AuthN/Z · rate limits · request log"] --> P["Policy engine<br/>data class → allowed models<br/>per-tool default mode · budgets"]
    P --> C["Semantic cache"]
    C --> R["Router service (stateless, < 20 ms)<br/>embed → quality + length per model<br/>→ live latency → mode utility<br/>OOD guard → topic fallback"]
    R --> F["Resilience<br/>timeouts · circuit breakers · next-best model"]
  end
  F --> M["Model fleet + registry<br/>small and large on-prem models<br/>capabilities · live speed · health"]
  M -->|"answer"| T
  R -. "every decision + inputs" .-> L[("Telemetry & feedback store<br/>decision · output · latency<br/>user feedback · sampled judge scores")]
  M -. "live speed / queue depth" .-> R
  L --> O["Offline pipeline<br/>active labelling where routers disagree<br/>judge validation · retraining"]
  O --> G{"Evaluation gate<br/>beats topic routing,<br/>no use-case regression"}
  G -->|"pass"| S["Shadow → canary 5–10% → all tools"]
  S --> R
```

The same design as text:

```
 internal tools (chat, IDE plug-in, ticket triage, BI assistant, agents)
        │  OpenAI-compatible API + routing hints (tool id, mode, data class, budget)
        ▼
 ┌──────────────── LLM gateway ─────────────────────────────────────────────────────┐
 │ authN/Z · rate limits · request logging                                          │
 │ policy engine: data class → allowed arms; tenant budgets; per-tool mode default  │
 │ semantic cache                                                                   │
 │ ROUTER SERVICE (stateless, <20 ms):                                              │
 │   embed → quality / depth / length predictors → latency from live fleet stats    │
 │   → mode utility → arm (+ cascade escalation hook) · OOD guard → safe default    │
 │ fallbacks: timeout / error → next arm; circuit breakers per arm                  │
 └──────┬──────────────────────────────────────────────┬─────────────────────────────┘
        ▼                                              ▼
 model fleet (registry: arms, capabilities,        telemetry & feedback store
 cost, live latency, health)                       (decision, output, latency, user
 small on-prem models · large on-prem              feedback, sampled judge scores)
 models · approved external APIs                              │
        ▲                                                      ▼
        │                              offline pipeline: labelling jobs (active sampling),
        └──── canary / shadow ◄──────── judge validation, retraining, evaluation gate
                                        (beats basic router + no per-use-case regression)
```

## Stages

| Stage | What ships | Exit criterion |
|---|---|---|
| 0. Prototype (this repo) | Offline-labelled router, CLI, measured modes | Beats the strongest basic router on held-out data with confidence intervals |
| 1. Shadow | Router runs beside the current default and logs what it *would* pick; the judge samples both answers | Head-to-head win rate and latency savings on real traffic match offline numbers |
| 2. Canary | Router serves 5-10% of traffic for 1-2 tools; automatic rollback on SLO or quality alerts | No regression in quality proxies (feedback, judged sample, task success) at the target savings |
| 3. General availability | All tools; per-tool modes and budgets; policy engine enforces data classes | Weekly evaluation gate in CI; drift dashboards; on-call runbook |
| 4. Continuous learning | Small exploration rate (contextual bandit) plus active labelling of disagreement prompts; periodic retraining | Each new model is onboarded with a few hundred labels; router release gated on the frozen benchmark plus fresh traffic samples |

## What has to be built beyond the prototype

* **Live latency.** Replace the static CPU profile with live per-arm queue depth, time to first
  token and tokens per second from the fleet. A fast mode on a saturated small model is not fast.
* **Quality signals at scale:**
  - user feedback (sparse and biased);
  - LLM-judge sampling (calibrated against human review each quarter);
  - task-level success: code compiles, ticket correctly routed, tool call executed.
* **Model onboarding.** A new arm gets labels on a few hundred prompts, chosen where existing arms
  disagree. Matrix factorisation and kNN predictors absorb it without retraining from scratch.
  The cost is measured in the "onboarding" experiment.
* **Governance.**
  - Data-class policies run *before* routing.
  - Audit logs record routing decisions.
  - Evaluation results are model-risk documentation.
  - Prompts and outputs follow the same retention rules as the tools.
* **Drift monitoring.** Track:
  - the OOD rate (the guard's gate value) per tool;
  - the arm-mix shift;
  - per-use-case quality proxies;
  - how far predicted latency is from actual.
* **Failure modes to design for:**
  - a router outage, which falls back to a static per-tool default;
  - an arm outage, handled by circuit breakers;
  - adversarial prompts that push work onto expensive arms, handled by budgets;
  - feedback loops, where routing decides which labels you get; small exploration and
    logging propensities fix this.

## Trade-offs we chose deliberately

* **Predictive routing first, cascade as an option.** Predicting before generation adds
  milliseconds. A cascade adds a whole small-model generation for every escalated prompt.
  Cascades pay off only when the small model's confidence is informative. We measure this rather
  than assume it.
* **Simple predictors (kNN, logistic, small MLP) over fine-tuned encoders.**
  - The literature and our learning curves show small gains from complexity at this data scale.
  - The simple predictors retrain in seconds.
  - Their decisions are explainable ("similar past questions were answered correctly by X").
* **One predictor, several modes.** Product teams choose a point on the quality-latency curve
  without retraining anything. Each mode's promise is checked on held-out data.
