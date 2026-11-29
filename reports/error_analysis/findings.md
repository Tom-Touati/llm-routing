# Error analysis: what goes wrong, and what to do about each part

Fresh test, 1,584 questions, balanced mode. Details:
[domains.md](domains.md) (`scripts/domain_errors.py`) and [guard.md](guard.md) (`scripts/guard_sim.py`).

## Where the losses come from (all questions)

| what happens | share of questions | what fixes it |
|---|---|---|
| No model in the pool answers satisfactorily | 21% | Not routing: a stronger model, retrieval, or tools |
| The chosen model fails, another one succeeds | 22% | Better routing |
| …and that other model was no slower | 10% | Better routing: this is the cheap, avoidable part |
| The chosen model succeeds but a faster one would have too | 3.3 s wasted per question on average | Better length and quality prediction for the small models |
| The chosen model's answer is broken (cut off, no parseable call…) | 3% | An output guard (below) |

The 0.6B model is the cheapest model that answers correctly on 49% of the questions some model can
answer, but the router sends it only 12%. The biggest remaining gain is recognising, ahead of time,
which questions the tiny model can handle.

## Domains, by diagnosis

| domain | share of all lost value | diagnosis | what to do |
|---|---|---|---|
| MMLU (general knowledge, multiple choice) | 23% | Per-question signal not learnable from neighbours: 25% → 100% of the training data changes nothing (0.385 → 0.382), though the best model varies a lot (diversity 0.83) | More of the same data will not help. Needs features that predict knowledge, for example the subject, or a cheap confidence probe of the small model |
| Text-to-SQL (Gretel) | 13% | 20% unsolvable; more data did not help (0.228 → 0.244) | Execution-checked retries (run the SQL, escalate on error) rather than more routing data |
| BFCL tool calling | 10% | 35% unsolvable; every model picks the wrong function 21–36% of the time | A pool problem: a model trained for tool use, and native tool calling with constrained decoding |
| xLAM tool calling | 8% | Format-limited: 13% of chosen answers have no parseable call (Granite 20%, Qwen3-1.7B 13%) | Constrained (grammar) decoding to force valid JSON calls; the output guard |
| TriviaQA (no context) | 7% | Pool-limited: 56% of questions no model knows | Retrieval, or a bigger model; routing cannot help |
| GSM8K maths | 5% | Small models loop: repetition in 17% of 0.6B answers, 13% coder, 11% 1.7B | Repetition penalty or stop sequences; the output guard |
| IFEval drafting | 2% | Granite and the coder are cut off on 23% of answers | Higher token limit for drafting, or exclude those models from it |
| **Banking77 triage** | 4% | **Data-limited: lost value falls from 0.386 to 0.299 as training data grows**; topic routing is far worse (0.441) | **Collect more labelled examples** |
| **ARC, FinQA, HotpotQA, SQuAD v2** | 3–8% each | **Data helps: 0.273 → 0.242, 0.264 → 0.238, 0.292 → 0.271, 0.319 → 0.290** | **Collect more labelled examples** |

Caveats: the learning curves use 3 random subsamples and have no confidence intervals. Datasets
with under 50 test questions (MBPP 22, IFEval 22, structured extraction 11) are too small to diagnose.

## Hallucination

Details: [../hallucination/results.md](../hallucination/results.md) (`scripts/hallucination.py`).

**What counts.** An answer that invents something the task can check. That means:
- answering a question the passage cannot answer;
- an "answer" whose words are not in the passage;
- a confident wrong trivia answer;
- a function, argument or value that was not offered;
- a table, column or Python API that does not exist;
- an intent not in the list;
- an extracted value not in the document.

63% of fresh-test questions are checkable this way. Multiple choice, maths and drafting are not:
a wrong answer there is not a hallucination.

**How reliable the label is.** Against the 20B judge's hallucination flags on 494 answers, it agrees
82% of the time, but the kappa is only 0.28. The two measure related but different things, so treat
the rates as indicative.

| model | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B | Qwen2.5-Coder-1.5B | Granite-3B |
|---|---|---|---|---|---|
| hallucination rate (checkable answers) | 23% | 23% | 17% | 23% | 16% |

Where it concentrates:
- **Closed-book trivia:** 72–88% of answers are confabulations. No model says "I don't know".
- **Unanswerable reading questions (SQuAD v2):** Qwen3-1.7B and the coder answer anyway about half the time, against about 20% for the others.
- **Banking triage:** the same two invent intents that are not on the list (27–33%), while Granite almost never does (2%).

**Using it in the router.** I tested a per-question prediction of each model's hallucination risk,
learned like the quality prediction, subtracted as a penalty. At the same speed:
- **Fast mode:** hallucinations fall from 21.2% to 19.7% (−1.5 points, CI −2.2 to −0.9), with no quality cost (+0.006).
- **Balanced mode:** a simpler penalty using each model's average rate does as well, −0.7 points.
- **Accurate mode:** nothing changes, because it already uses the most reliable model.

**Conclusion.** Routing can shave hallucinations a little for free. Most of them, though, come
from questions no small model knows the answer to. Those need abstention (a prompt that allows
"I don't know", or a confidence threshold) or retrieval, not a different routing choice.

## Handling broken outputs: an output guard

After the chosen model answers, cheap checks that need no reference answer flag a broken output.
On a flag, the question is re-sent to the router's next-best model, and the user waits for both.

| balanced mode | fires on | false alarms | quality | time |
|---|---|---|---|---|
| no guard | | | 0.558 | 11.1 s |
| strict guard: empty, cut off, no parseable call, unknown function, invalid JSON, no letter or number, code or SQL syntax | 2.9% | 20% | **0.569** | **11.5 s** |
| same plus a repetition detector | 7.3% | 49% | 0.568 | 12.6 s |

The strict guard adds +0.011 quality (CI +0.005 to +0.017) for 0.4 s more per answer. That is more
quality per second than switching to a slower mode. The repetition detector also fires on correct
answers with repeated lines (code, tables), so it costs time for no extra quality.

In production, also prevent the errors before they happen:
- force valid JSON for tool calls and extraction with constrained decoding (llama.cpp grammars);
- add a repetition penalty and stop sequences for maths;
- set per-model token limits, since Granite runs long.

## Tool calling: what is and isn't tested

The tool-calling questions (BFCL v3, xLAM) test whether a model *writes the right call*: the
function schemas are in the prompt as text, and the model must reply with a JSON list of calls,
graded on function names and arguments. Nothing is executed, no tool result goes back to the
model, there are no multi-step tasks, and there are no "no tool needed" cases.

A real tool-use test would pass tools through the native `tools` API, execute the calls against
sandboxed stubs, feed the results back over several turns, and include irrelevant-tool cases (BFCL's
irrelevance set) to check that models abstain.
