# Demo rehearsal (full-data artifact, clean code)

Run on the research T4 box's CPU with 2 threads, while other jobs shared those 2 cores, so wall-clock times are
2-3x slower than on a laptop. Routing decisions do not depend on the machine (relative timing).

| file | command |
|---|---|
| `bench.txt` | `llm-router bench --threads 2` (speed per model, speed factor, model usage under both timings) |
| `sample_run.txt`, `sample_transcript.jsonl` | `llm-router run questions_six.txt --vs-basic --max-resident 2` (6 of the 16 sample questions, answered) |
| `ask.txt` | `llm-router ask "<unseen question>" --compare-modes --vs-basic` |
| `route_only.txt` | `llm-router run samples/sample_inputs.txt --route-only --compare-modes` (all 16, every mode) |
| `route_only_abs.txt` | the same with `--timing absolute` (choices follow this machine's own speeds) |

What the rehearsal showed and what was fixed afterwards: routing took 0.3-0.6 s per question (now 35-160 ms on
the same box); an unfenced SQL retry slipped past the schema check (now checked); the Hebrew sample question got a
garbled answer from every model (replaced in samples/ by a high-stakes English request).
