# Demo messages under each balanced candidate (exploratory)

Shipped artifact, same scores, hallucination penalty and gates as the engine (T4 demo code); reference-CPU seconds per model. * = the no-task gate answers with the 0.6B whatever the setting. hyb = k per doubling plus a linear cost per reference second beyond 15 s.

| message | shipped (lam 0.0173/s) | k = 0.10 | k = 0.11 | hyb 0.08 + 0.02/s | hyb 0.10 + 0.01/s | ref s (0.6b / 1.7b / 4b / coder / granite) |
|---|---|---|---|---|---|---|
| toaster oven | 4b | 4b | coder | 4b | 4b | 1.8 / 5.4 / 11.5 / 3.0 / 15.9 |
| taverna | 4b | 4b | 4b | 4b | 4b | 1.8 / 4.2 / 10.4 / 2.9 / 14.4 |
| how to python code a list | 4b | coder | coder | coder | coder | 3.1 / 3.5 / 8.2 / 3.0 / 8.4 |
| how much is 2+2 | 1.7b | 0.6b | 0.6b | 4b | 0.6b | 1.8 / 5.1 / 12.4 / 6.5 / 26.7 |
| what's the capital of Canada? | 4b | 4b | 4b | 4b | 4b | 0.8 / 1.8 / 4.2 / 1.5 / 3.7 |
| prove that sqrt 2 is irrational | 1.7b | 0.6b | 0.6b | 0.6b | 0.6b | 1.4 / 7.6 / 19.0 / 6.7 / 26.1 |
| write a SQL query for the 5 most recent orders | 1.7b | coder | coder | 4b | coder | 1.8 / 4.7 / 10.7 / 3.3 / 17.5 |
| summarise this: the meeting moved to Friday ... (unfamiliar) | 4b | 4b | 4b | 4b | 4b | 1.2 / 3.6 / 9.4 / 2.1 / 11.3 |
| explain how transformers use attention | 4b | 1.7b | 1.7b | 1.7b | 1.7b | 0.9 / 2.7 / 8.9 / 1.6 / 9.5 |
| yo | 0.6b* | 0.6b* | 0.6b* | 0.6b* | 0.6b* | 1.4 / 3.3 / 8.1 / 2.6 / 10.0 |
| i love toast (unfamiliar) | 0.6b* | 0.6b* | 0.6b* | 0.6b* | 0.6b* | 1.1 / 3.3 / 8.8 / 1.8 / 10.8 |
