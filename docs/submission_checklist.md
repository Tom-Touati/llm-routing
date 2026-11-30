# Submission checklist: each requirement of the assignment, with its evidence

Assignment: *Take-Home Assignment: LLM Routing* (build a local, no-cost router and demonstrate how
it selects between open-source language models). Every row below was checked on 2026-11-29.
Machine-level checks (clean install, models, demo, tests) ran on a fresh CPU-only Ubuntu machine
with the GPU hidden, following the README word for word: [reports/demo/](../reports/demo/).

## Objective and constraints

| requirement | status | evidence |
|---|---|---|
| Research LLM-routing approaches | done | [docs/literature.md](literature.md): rule-based, topic/semantic, per-question learned (kNN, MF, BERT as in RouteLLM, RouterDC), cascades (FrugalGPT, AutoMix), LLM-as-router (Arch-Router), bandits; [docs/gap_analysis.md](gap_analysis.md) compares our evaluation to LLMRouterBench, RouteLLM and RouterBench |
| Choose one and implement a working router | done | cluster router, selected on validation data and pre-registered ([reports/prereg.md](../reports/prereg.md)); shipped in `artifacts/router/`; code in `src/llm_router/routers/` |
| At least two small open models from Hugging Face | done | five GGUF models (0.6B–4B, Qwen3, Qwen2.5-Coder, Granite 4.2), all Apache-2.0, downloaded by `scripts/download_models.py` ([configs/models.yaml](../configs/models.yaml)) |
| Runs locally; no paid APIs, cloud services, credits or subscriptions | done | inference by llama.cpp (`llama-cpp-python`) on CPU; embeddings by fastembed (ONNX, CPU); no API key anywhere in the demo path. The GPU servers were only used offline to build training labels |
| Small models that run comfortably on a laptop | done | largest is 4B at 4-bit (2.5 GB); measured peak memory on the sample file: 7.5 GB with `--max-resident 2`, 14.6 GB with all five preloaded, same total time ([reports/demo/SUMMARY.txt](../reports/demo/wave1_artifact/SUMMARY.txt)) |

## 1. Build

| requirement | status | evidence |
|---|---|---|
| Review several routing algorithms and select one | done | literature review above; over a dozen variants implemented and compared under one protocol, including RouteLLM's routers retrained and an LLM as router ([reports/llm_router/results.md](../reports/llm_router/results.md)) ([reports/test/results.md](../reports/test/results.md), [reports/fresh_test/results.md](../reports/fresh_test/results.md)) |
| Route between 2+ local Hugging Face models | done | the router chooses among the five models per question; transcript shows several different models chosen for the sample file |
| Selected model and routing decision visible | done | every answer prints the mode, chosen model, one-line reason, a table of predicted quality and latency for all five, routing time, and with `--vs-basic` topic routing's pick ([reports/demo/sample_run.txt](../reports/demo/sample_run.txt)) |
| Clear setup and run instructions | done | [README.md](../README.md) quick start; followed verbatim on a clean machine (install, download, bench, run) |

## 2. Demonstrate

| requirement | status | evidence |
|---|---|---|
| Router works with the separate sample-input file | done | `llm-router run samples/sample_inputs.txt --vs-basic`: 16 questions over all eight use cases; with the full-data artifact balanced mode picks Qwen3-4B 8, Qwen3-1.7B 5, Qwen2.5-Coder 3 (fast mode: four models), routing 35–160 ms on a busy 2-core box ([reports/demo/sample_run.txt](../reports/demo/sample_run.txt), [sample_transcript.jsonl](../reports/demo/sample_transcript.jsonl)). Any file of questions works (`.txt`, `.jsonl`, `.json`, `.csv`) |
| 3 additional questions given in the interview | ready | `llm-router chat --max-resident 2` (interactive) or `llm-router ask "..."`; rehearsed with three unseen questions and the interactive mode ([unseen_1.txt](../reports/demo/wave1_artifact/unseen_1.txt), [unseen_2.txt](../reports/demo/wave1_artifact/unseen_2.txt), [unseen_3.txt](../reports/demo/wave1_artifact/unseen_3.txt), [chat.txt](../reports/demo/wave1_artifact/chat.txt), [ask.txt](../reports/demo/ask.txt)) |
| Selected model and generated output for every question | done | same transcripts: model, reason, then the full streamed answer |
| Runs live on the presenter's machine | to do on the day | run `llm-router bench` once on the laptop (measures its CPU speed; with the default relative timing the choices are the evaluation's on any laptop, only the seconds shown change), then the sample file. Validated on CPU-only machines; the laptop itself is not available to this check |

## Presentation (15 minutes, 5–8 slides)

| requirement | status | evidence |
|---|---|---|
| 5–8 slides | done | 8 slides: deck "Local LLM Router" (claude.ai artifact, exports to PowerPoint/PDF) |
| Routing algorithms reviewed | done | slide 2 "Six ways to choose a model" |
| Selected approach | done | slide 3 "Predict quality and latency per model, then let the mode choose" |
| Implementation and demo | done | slide 3 (how it decides), slide 5 (modes and demo commands) and the live demo |
| Key trade-offs | done | slide 4 (how to read the scores), slide 5 (results and modes with confidence intervals), slide 6 ("Topic routing is hard to beat; latency is the lever": LLM as router, cascades, answer checks, hallucination) |
| Stages to production | done | slide 7 (serving: gateway, load-aware routing, load balancing, autoscaled pools, tools) and slide 8 (robustness by layer, monitoring and alerts, stages 0–4) |

## Production thinking and bonus

| requirement | status | evidence |
|---|---|---|
| How to evolve the prototype into production | done | [docs/production_design.md](production_design.md): priorities, serving and load balancing, tools, robustness, monitoring with alert thresholds, stages with exit criteria, governance, failure modes |
| Bonus: architecture chart or diagram | done | Mermaid diagram in [docs/production_design.md](production_design.md) (renders on GitHub) and slide 7 |

## Deliverables

| deliverable | where |
|---|---|
| Code: router and supporting files | `src/llm_router/`, `artifacts/router/`, `scripts/`, `configs/`; 31 unit tests pass (`pytest`) |
| README: local setup and run steps | [README.md](../README.md) |
| Slides | "Local LLM Router" deck (8 slides + 4 appendix slides: ablations, high-stakes requests, when the smallest model is enough) |
| Demo: live local execution | `llm-router run samples/sample_inputs.txt` and `llm-router chat --max-resident 2`; rehearsal transcripts in [reports/demo/](../reports/demo/) |

## Known limits, stated up front

* The gain over topic routing is real but small: on fresh test 3 (5,731 never-seen questions, trained
  on 16,168) the shipped recipe is +0.0038 AUC (p < 0.01) [+0.0012, +0.0064]; earlier, +0.0072 (p < 0.01)
  for the cluster router alone and +0.0048 (p = 0.06) for the full recipe on the 1,584-question second-wave
  fresh test; the first, smallest test was not significant (+0.002).
* Out of distribution it loses: on seven never-used datasets the router alone is −0.027 against topic
  routing (pre-registered), and the shipped system with its unfamiliar-question gate −0.014.
* The shipped artifact is trained on all 24,879 labelled questions; its held-out estimate is the same
  recipe trained without fresh test 3 (reports/ablations_fresh3/). The pre-registered scale test was still
  running at packaging. The ridge length model (+0.0021**) passed its adoption rule but is not shipped yet.
* Balanced mode's price of waiting (κ 0.08 per doubling + 0.02/s past 15 s, the user's choice) was chosen
  on validation; on the held-out never-used datasets it is −0.011** in quality against the old per-second rule,
  slightly faster (reports/balanced_tradeoff/decision.md). Real conversation openers were still running.
* Small talk and very simple requests are recognised by detectors trained on judge-written messages;
  real traffic is more varied, so their thresholds should be rechecked on logged requests.
* Latency predictions are the weakest part: real times run 1.5–3x the prediction on short prompts
  (a fixed per-call cost the speed profile does not have). Choices are unaffected.
* The routing data covers eight internal-tool use cases in English; questions far from them fall
  back to topic routing.
