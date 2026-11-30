# Demo rehearsal (shipped artifact, final code)

Run on the research T4 box's CPU with 2 threads (GPU unused), following the README. Routing decisions do not depend
on the machine (relative timing); seconds are shown in this machine's time, from a `bench` taken while other jobs
shared the cores, so the predictions run high here.

| file | command |
|---|---|
| `bench.txt` | `llm-router bench --threads 2`: speed per model, speed factor, model usage under both timings |
| `sample_run.txt`, `sample_transcript.jsonl` | `llm-router run samples/sample_inputs.txt --vs-basic --max-resident 2`: all 16 sample questions answered |
| `route_only.txt` | `llm-router run samples/sample_inputs.txt --route-only --compare-modes`: every mode, no generation |
| `route_only_abs.txt` | the same with `--timing absolute` (choices follow this machine's own speeds; earlier artifact build) |
| `chat.txt` | `llm-router chat`: a trivia question, then `:mode fast` and an emergency (escalated by the high-stakes gate) |
| `ask.txt` | `llm-router ask "<unseen question>" --compare-modes --vs-basic` |

What it shows: balanced mode uses four models over the 16 questions (Qwen3-4B for the hard and unfamiliar ones,
Qwen3-1.7B, Qwen2.5-Coder for SQL and code); the high-stakes gate escalates the data-leak request and the forklift
emergency (and, as false alarms, the invoice extraction and the room-booking call); the answer checks catch an
invented SQL column twice and retry. After this run, the tool-call check was fixed to accept `{"function": ...}`
calls (the 4B answer it rejected here was valid).
