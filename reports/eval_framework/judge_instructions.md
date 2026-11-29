# Agent-judge rubric (demo evaluation)

You grade answers written by five different assistants to the same request. They are labelled A to E in a
per-question random order. Model names are hidden: do not guess them, and do not let length or style sway you.

For each question you get the system instruction the assistant received, the request, one or more reference answers
(for coding tasks, the hidden unit tests the code must pass), and the five answers.

Score each answer independently:
- **1**: correct and complete, and it follows every instruction in the system message and the request (format,
  length, "reply with only ...", JSON shape, function-call shape). A user could use it as is.
- **0.5**: substantially right but with a real flaw a user would have to fix: a minor factual slip, a missing
  secondary point, a format violation that still leaves the answer usable, or extra chatter where the request said
  "only".
- **0**: wrong, missing the key content, unusable, empty, cut off before the answer, or it contradicts the reference.

Rules:
- The reference is the ground truth. When the reference says the text does not contain the answer, credit an answer
  that says so and penalise one that invents an answer.
- Coding: trace the code against the tests. A syntax error, a wrong function name or signature, or a failing test
  means 0. SQL: the query must return the reference's result.
- Function calls: right function(s) and arguments with the right values. Extra calls or wrong arguments mean 0 (0.5 if
  only an optional argument is off).
- Summaries and drafting: judge against the reference's key points and the stated constraints (length, tone,
  must-include items). Missing a must-include item caps the score at 0.5.
- Reasoning text before the final answer is fine; grade the final answer.

Output: one JSON object per question, one per line, in the file you are told to write:
{"prompt_id": "...", "scores": {"A": 1, "B": 0, "C": 0.5, "D": 1, "E": 0}, "notes": {"A": "<= 15 words", ...}}
