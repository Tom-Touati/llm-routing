# Requirement-level diagnostics

2769 questions broken into typed requirements; 998 answers graded requirement by requirement.

## What questions ask for

Requirements per question: 1: 2150, 2: 258, 3: 67, 4: 291, 5: 3

| use case | factual_recall | grounding | arithmetic | reasoning | code | tool_call | extraction | classification | summary_coverage | format_constraint | style_edit | other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| analyst | 1% | 0% | 70% | 9% |  |  | 7% |  |  | 12% |  | 0% |
| developer | 7% | 8% | 8% | 15% | 31% | 3% | 22% | 0% |  | 8% |  | 0% |
| drafting_rewriting | 5% | 1% | 1% | 5% | 0% |  | 14% | 1% | 1% | 34% | 30% | 6% |
| general_knowledge | 24% | 1% | 4% | 11% |  |  | 6% | 47% |  | 6% |  | 0% |
| knowledge_qa_context | 13% | 0% | 0% |  |  |  | 84% |  |  | 2% |  |  |
| summarization |  |  |  |  |  |  |  |  | 91% | 8% | 1% |  |
| tool_calling | 1% | 8% | 6% | 4% | 0% | 68% | 8% | 1% |  | 4% |  | 0% |
| triage_extraction |  |  |  |  |  |  | 1% | 99% |  |  |  |  |

## Where each model fails

![failure heatmap](failure_heatmap.png)

| model | requirements | addressed | partial | missed | hallucinated | vague |
|---|---|---|---|---|---|---|
| granite-4.2-3b | 289 | 73% | 8% | 20% | 10% | 2% |
| qwen2.5-coder-1.5b | 289 | 54% | 11% | 35% | 15% | 1% |
| qwen3-0.6b | 286 | 47% | 9% | 45% | 19% | 2% |
| qwen3-1.7b | 289 | 66% | 12% | 22% | 13% | 0% |
| qwen3-4b | 289 | 78% | 6% | 16% | 7% | 1% |

![hallucination and vagueness](halluc_vague.png)

Sanity check: share of requirements met vs the automatic grader's score, Pearson r = 0.57 over 823 auto-graded answers.

## Best model per requirement type

| requirement type | best model | addressed |
|---|---|---|
| factual_recall | qwen3-1.7b | 53% |
| grounding | granite-4.2-3b | 75% |
| arithmetic | granite-4.2-3b | 82% |
| reasoning | granite-4.2-3b | 78% |
| code | granite-4.2-3b | 78% |
| tool_call | qwen3-4b | 96% |
| extraction | qwen3-4b | 67% |
| classification | qwen3-4b | 78% |
| summary_coverage | qwen3-4b | 92% |
| format_constraint | granite-4.2-3b | 87% |
| style_edit | qwen3-4b | 73% |
| other | qwen3-1.7b | 100% |

Cells hold about 25 questions per use case, so per-type differences of under ~15 points are noise.

## Independent audit (blind Claude annotators)

144 graded answers (197 requirements), stratified by use case, re-graded blind by Claude subagents (`scripts/audit_tools.py`).

* Requirement verdict agreement 80%, Cohen's kappa 0.64; the auditor is slightly stricter (most disagreements are local 'addressed' or 'missed' vs audit 'partial').
* Hallucination flag agreement 88%; vagueness 98%.
* Breakdowns judged reasonable: 81%. Weakest on drafting (exact format and keyword constraints left out) and context Q&A; complete on summarisation and triage.
