# Locked reserve (do not touch without a pre-registration)

Unseen questions kept for confirming promising router candidates (user request, 2026-11-29).
Built by `scripts/build_reserve.py` (deterministic, seed 71); file checksums in `MANIFEST.json`.

- `reserve_in.jsonl` (12,222): more questions from 9 of the 16 auto-graded sources, excluding every question
  of the first and second waves. The other 7 sources (arc_challenge, bfcl_v3_ast, finqa, gsm8k, ifeval,
  liquid_structured_extraction, mbpp) have no unused questions left.
- `reserve_ood.jsonl` (3,364): datasets never used in development: OpenBookQA, CommonsenseQA, SciQ (multiple
  choice), SVAMP (arithmetic), HumanEval (code run against tests), BoolQ (yes/no over a passage), CLINC150
  (intent triage). Every reference answer scores 1.0 under its grader (checked 2026-11-29).

Rules
1. Nothing here is labelled, embedded for training, or inspected question by question until a committed
   pre-registration names the candidate(s), the rival and the decision rule.
2. Every use is appended to `USAGE.md` (date, commit of the pre-registration, which rows, what was run).
3. Rows used for a confirmation are never reused for development afterwards.
