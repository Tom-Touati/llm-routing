# LLM Router: local, zero-cost routing between small open models

The router sends each question to the most suitable of several small Hugging Face models running
locally on CPU. It predicts, for every model, **how good the answer will be** and **how long it will
take on this machine**, then picks according to a **routing mode**:

| mode | what it optimises |
|---|---|
| `fast` | best predicted quality that fits a latency budget |
| `balanced` (default) | the quality-per-second knee, fitted on validation data |
| `accurate` | highest predicted correctness, penalising uncertain predictions |
| `deep` | completeness and reasoning depth; may use a thinking-enabled model |

Every answer shows the selected model, the predicted quality and latency of every option, and a
one-line reason. `--vs-basic` also shows what a basic router would have chosen.

Everything runs locally: no paid APIs, no cloud calls at run time.

## Quick start (demo laptop)

Requirements: Python 3.10+, about 8 GB free RAM and about 8 GB free disk. No GPU is needed.

```powershell
git clone <this repo> llm_routing; cd llm_routing
python -m venv .venv; .\.venv\Scripts\Activate.ps1      # macOS/Linux: source .venv/bin/activate
pip install -e ".[demo]"
python scripts/download_models.py        # GGUF files into models/ (about 6 GB, one-off)
llm-router bench                         # measures this machine's speed per model (about 2 min)
llm-router run samples/sample_inputs.txt
```

Other ways to run it:

```powershell
llm-router ask "Write a SQL query for the top 5 customers by revenue" --compare-modes --vs-basic
llm-router chat --preload                # interactive: type questions; ':mode deep', ':compare', ':q'
llm-router run questions.txt --mode fast --out transcript.jsonl
llm-router run questions.txt --route-only   # decisions only, no generation
```

Input files can be `.txt` (questions separated by blank lines, or one per line), `.jsonl`
(`question` field), `.json` (a list) or `.csv` (`question` column).

If `llama-cpp-python` cannot load a model architecture, run llama.cpp's `llama-server` for each
model and pass `--backend server --server-urls urls.json` (`{"model-id": "http://127.0.0.1:8081"}`).

## How it works

```
question ──► embed (bge-small, ONNX) + text features ──► quality / depth / length predictors per arm
                                                              │
       CPU speed profile of this machine (llm-router bench) ──┤──► predicted latency per arm
                                                              ▼
                                          routing mode (utility) ──► chosen arm ──► local model (llama.cpp)
```

* **Arms** are a model plus its generation settings, so Qwen3.5-4B with thinking and without
  thinking are separate options.
* The **predictors** are trained on a labelled matrix: about 6k prompts × every arm, answered by
  the real quantized models and graded automatically (execution, exact/numeric match, official
  IFEval checkers) or by a larger judge model with a validated rubric.
* The prompts are organised around the **internal AI tools of a large company**: developer
  assistant, knowledge Q&A over documents, summarisation, triage/extraction, analyst maths and
  tables, tool calling, drafting/rewriting, and general knowledge.
* An **out-of-distribution guard** shrinks predictions toward the per-arm averages when a question
  looks unlike anything in training. Routing then degrades to "best single model for this mode"
  instead of trusting an extrapolation.

## Reproducing the research

The research steps run on a GPU box. They are written for an AWS spot instance and are resumable
after preemption.

```bash
scripts/remote.sh push                                   # from the workstation
bash scripts/bootstrap_remote.sh                         # on the box: env + llama.cpp (CUDA)
python -m llm_router.data.build_benchmark                # data/benchmark.jsonl
python scripts/download_models.py && python scripts/download_models.py --judges --max-vram-gb 15
bash scripts/label_all.sh data/benchmark.jsonl           # every arm answers every prompt (graded)
python -m llm_router.judge --judge-id gpt-oss-20b --url http://127.0.0.1:8099 --prompts-filter judge_reference
python scripts/run_experiments.py --stage dev            # model/feature choices, test split untouched
# write and commit reports/prereg.md (see reports/prereg_TEMPLATE.md), then:
python scripts/run_experiments.py --stage test
python scripts/make_report.py reports/test
```

Evaluation protocol highlights (details in `reports/test/results.md`):

* **Basic routers are tuned as hard as ours.** Length, keyword rules, zero-shot semantic category,
  and category with gold labels all use the same data, the same tuning budget and the same
  decision rule.
* **No optimism from the test set.** Curves are traced over operating points fixed before seeing
  test labels; a hull over test points would inflate noisy routers. A shuffled-label control
  must show no gain.
* **Statistics:**
  * paired stratified bootstrap and matched-latency permutation tests, with Holm correction;
  * leave-one-use-case-out and repeated splits;
  * learning curves and label-source variants;
  * a blind fresh question set, judged head-to-head;
  * an end-to-end replay through this CLI.

## Repository map

```
configs/          models & arms, datasets, benchmark sizes, use-case exemplars
src/llm_router/   graders, benchmark builder, labelling, judge, routers, modes, evaluation, CLI
scripts/          remote bootstrap, model download, labelling, CPU benchmark, experiments, report
docs/             literature review
reports/          results and figures
samples/          stand-in sample input file
tests/            unit tests (pytest)
```
