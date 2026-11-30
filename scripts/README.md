# scripts/

Command-line entry points. The library they drive is `src/llm_router/` (install with `pip install -e .`).
Every Python script is run from the repository root as `python scripts/<name>.py`; its docstring says what it
reads and writes. Shell scripts run on the GPU research box.

## Ship and demo

| script | what it does |
|---|---|
| `build_artifact.py` | builds `artifacts/router/` from every labelled question (recipe: `src/llm_router/build.py`) |
| `bench_cpu.py` | measures CPU prefill and decode speed per model (called by `llm-router bench`) |
| `download_models.py` | downloads the GGUF model files |
| `validate_demo.sh` | the README quick start end to end on a CPU, with transcripts in `runs/demo/` |
| `start_servers.py` | one CPU `llama-server` per model (fallback backend) |
| `render_slides.py` | renders the deck to PNG and PDF on a server |

## Data and labels

| script | what it does |
|---|---|
| `build_more.py`, `build_reserve.py`, `fresh_set.py`, `golden.py` | second wave, locked reserves, blind fresh set, golden answers |
| `label_all.sh`, `label_more.sh`, `label_wave3.sh`, `label_ood.sh` | every model answers every question (waves 1-3, OOD reserve) |
| `judge_all.sh`, `judge_rest*.sh`, `judge_agreement.py` | judge grading of open-ended answers, and its validation |
| `multi_sample.py`, `noise_ceiling.py` | label noise: resampled answers and the ceiling they imply |
| `contamination_probe.py`, `contamination_report.py` | memorisation of public benchmark questions |
| `consequence.py`, `consequence_round.sh` | the high-consequence judge round and its detector |
| `inspect_pilot.py` | graded pilot generations for manual review |

## Pre-registered tests (protocols in `reports/prereg*.md`)

| script | what it does |
|---|---|
| `run_experiments.py`, `run_test_stage.sh` | development and the first locked test |
| `fresh_test.py`, `fresh_test_qa.py` | fresh test on the second wave (cluster router; answer-space router) |
| `heldout_test.py` | fresh test 3 (more training data) and the 7 never-used datasets (OOD) |

## Evaluation and analysis

| script | what it does |
|---|---|
| `ablations.py` | the ablation appendix: every moving part of the shipped system, one at a time, on fresh test 3 |
| `fresh_standard.py`, `standard_report.py`, `fresh_ratios.py` | literature metrics (APGR, CPT, Gain@Best, ...) and routing ratios |
| `heldout_curves.py` | held-out quality-latency curves (the AUC chart) |
| `shipped_modes_fresh.py`, `shipped_safety_fresh.py`, `demo_eval.py`, `replay_e2e.py` | the shipped artifact mode by mode, and end to end |
| `domain_errors.py`, `headroom.py`, `facet_report.py`, `eval_framework.py` | where routing loses, and why |
| `hallucination.py`, `guard_sim.py`, `thresholds_by_requirement.py`, `small_margin.py` | hallucination, answer checks, thresholds from error budgets |
| `remote_detect.py`, `remote_questions.py` | unfamiliar-question detectors and the gate's leave-one-dataset-out evaluation |
| `calibration_mix.py`, `pool_lab.py`, `length_lab.py`, `repr_experiment.py`, `embed_all.py` | calibration, pool choice, length model, embedders |

## Alternatives that were tried (exploratory; all reported, none shipped)

| script | what it does |
|---|---|
| `llm_router_label.py`, `llm_router_eval.py` | an LLM as the router |
| `routellm_bert.py`, `routellm_eval.py`, `external_routers.py` | RouteLLM and other published routers |
| `cv_lab.py`, `answer_space_lab.py`, `skills_experiment.py`, `cards_experiment.py` | other router families |
| `build_fewshot.py`, `judge_best3.py` | few-shot examples and best-of-3 answering |

## Research box operations

`bootstrap_remote.sh`, `gpu_setup.sh`, `detect_machine.sh`, `serve_model.sh`, `stop_model.sh`, `probe_all.sh`,
`throughput_probe.py`, `remote.sh` and the queue scripts (`post_label.sh`, `stage_b*.sh`, `emb_queue.sh`, ...).
