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

Laptop notes:

* With 16 GB RAM, add `--preload` so all five models stay in memory (about 7.5 GB of weights), and
  answers don't wait for a model to load. With 8 GB, use `--max-resident 2`: models load on demand,
  and the CLI reports load time separately from answer time.
* Run `llm-router bench` once on the demo machine. It measures each model's CPU speed and writes
  `artifacts/cpu_profile.json`, which the latency predictions use. The shipped profile was measured
  on a 3-thread server CPU, so a modern laptop is usually faster.
* The prebuilt `llama-cpp-python` CPU wheel needs AVX2; it crashes with ILLEGAL_INSTRUCTION on older
  CPUs. On such a machine, build it from source (`pip install llama-cpp-python --no-binary :all:`),
  or download a llama.cpp release, run `python scripts/start_servers.py --bin <path to llama-server>`,
  and pass `--backend server --server-urls artifacts/server_urls.json`.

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

## Results

Full report: [reports/test/results.md](reports/test/results.md). Pre-registration:
[reports/prereg.md](reports/prereg.md), committed before the test split was opened.

* **The benchmark:**
  - 3,426 questions from 20 public datasets, grouped into 8 internal-tool use cases;
  - five models answered every question: Qwen3 0.6B, 1.7B and 4B, Qwen2.5-Coder 1.5B and Granite 4.2 3B;
  - answers were graded automatically, or by a 20B judge for summaries and rewrites.
* **Pre-registered claim (test split, 479 questions):** the validation-selected router (cluster
  routing, 64 clusters) against trained topic routing:
  - **+0.002 AUC, 95% CI −0.008 to +0.011. Not significant.**
* **Exploratory, not claimed:**
  - kNN with topic fallback: +0.010, CI +0.000 to +0.020;
  - kNN on the 0.6B model's own hidden states: +0.009, CI −0.005 to +0.023.
* **Supporting evidence:**
  - our router is ahead in 4 of 5 split seeds;
  - it wins on triage/extraction and drafting, and ties on the other six use cases;
  - kNN's lead grows with training data (+0.004 at 240 questions, +0.010 at 2,400);
  - the shuffled-label control shows no gain.
* **Rivals that lose clearly:**
  - RouteLLM's released classifier, −0.11;
  - a confidence cascade, −0.10.
* **Rivals that match topic routing:** Arch-Router as topic picker, −0.005.
* **Headroom:** a perfect per-question oracle reaches 0.79 AUC, against 0.62 for topic routing.
* **Richer question descriptions (exploratory, validation split):** none beat the topic table by a
  margin we can detect at about 400 questions, and every interval includes zero:
  - a card per question written by a 4B model (topics, fields, expected answer, pitfalls): −0.003;
  - predicted skill requirements: +0.007;
  - the 0.6B model's own hidden states: +0.012.
  Reports: [cards](reports/cards/results.md), [skills](reports/skills/results.md).
* **Judge checks** ([reports/judges/agreement.md](reports/judges/agreement.md)):
  - the 20B judge recovers the automatic graders' pass/fail with AUC 0.77 (525 answers);
  - it agrees with a second judge family, Phi-4, at weighted kappa 0.71 on correctness (330 answers);
  - a blind Claude audit of 144 requirement-level verdicts agrees 80% (kappa 0.64).
* **Where models fail** ([reports/facets/facets.md](reports/facets/facets.md)): grading answers
  requirement by requirement shows no model is best at everything. Granite 3B misses fewer
  arithmetic, reasoning and code requirements than Qwen3-4B; Qwen3-4B leads on tool calls, summaries
  and classification. The 0.6B model hallucinates on 19% of requirements, against 7% for the 4B.

The shipped router is the pre-registered selection (cluster routing). Its modes are fitted on
validation data.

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
