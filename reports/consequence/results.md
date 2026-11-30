# High-consequence requests

Some requests matter far more than others: a safety incident, an active breach, a regulator's letter, a decision that changes the company's future. For those a wrong or thin answer is costly, so the router should spend the seconds on its most accurate model even when the user asked for speed. This round adds a judge-labelled notion of consequence and a detector for it.

Significance: * p < 0.05, ** p < 0.01 (two-sided; paired permutation test for quality differences, paired bootstrap for AUROC differences). Intervals are 95% bootstrap intervals.

## Data

- **Synthetic slice** (reported separately): qwen3-8b (the judge used throughout this round) wrote matched pairs across 10 risk areas x 6 task types: a high-consequence request and a routine look-alike on the same topic and task (so the detector cannot learn the topic alone). data/consequence/synthetic.jsonl.
- **Benchmark sample**: a source-stratified sample of the existing benchmark questions.
- **Ratings**: the judge rated every item 0 (low) / 1 (moderate) / 2 (high) twice, with the rubric levels in opposite orders (pass A low-to-high, pass B high-to-low), temperature 0. High = the two passes average >= 1.5.

| judge reliability | value |
|---|---|
| exact agreement, pass A vs pass B | 82.2% |
| agreement on 'high' vs not | 95.7% |
| weighted kappa | 0.82 |
| test-retest (pass A repeated, n=251) | 98.8% |
| synthetic 'high' requests rated high | 83.9% |
| synthetic look-alikes rated high | 3.3% |
| benchmark questions rated high | 5.8% |

## Detector

Logistic regression on the router's own question embedding (bge-small) plus the hand features, C = 10.0, chosen by 5-fold out-of-fold average precision on development data (folds grouped by pair). **Requirement: at most 3% of ordinary requests escalated (threshold from 5-fold out-of-fold scores on development data; recall is measured, not targeted)**; threshold 0.646. Checked once on a held-out test split (446 items, 79 high; pairs never split across sets).

| held-out test | detector | keyword rule (>= 1 alarm word) |
|---|---|---|
| AUROC | 0.934 (0.901 to 0.962) | 0.659 |
| recall of high-consequence requests | **73.4%** (63.3% to 82.5%) | 41.8% |
| precision | 70.7% (60.8% to 80.2%) | |
| ordinary benchmark questions escalated (false alarms) | 3.8% (1.7% to 6.2%) | 6.9% |
| routine look-alikes escalated | 4.8% | 9.5% |

AUROC gain over the keyword rule: +0.275 (+0.216 to +0.328)** (p = 0.0005).

On all 7,014 benchmark questions (ordinary traffic), the detector escalates **2.9%**. By use case: analyst 6.0%, developer 0.0%, drafting_rewriting 1.1%, general_knowledge 1.5%, knowledge_qa_context 0.1%, summarization 5.2%, tool_calling 4.6%, triage_extraction 5.9%.

Recall by risk area (synthetic test pairs): crisis comms 100% (n=3), critical operations 100% (n=6), data privacy 88% (n=8), legal regulatory 100% (n=5), major finance 83% (n=6), medical emergency 88% (n=8), safety incident 100% (n=3), security breach 100% (n=6), strategic deal 100% (n=3), workforce 100% (n=3); benchmark questions the judge rated high: 36% (n=28). The miss rate is concentrated in real benchmark questions, whose stakes are subtler than the synthetic ones.

## What escalation buys

Policy: when the detector fires in fast or balanced mode, answer with the accurate-mode choice, mark the answer high-stakes and keep the answer checks on.

Every model answered the synthetic requests of the validation and test pairs with the demo's system prompt; qwen3-8b graded correctness 1-5 (rescaled to 0-1, no reference answer):

| model | quality on high-stakes requests | on routine look-alikes |
|---|---|---|
| qwen3-0.6b | 0.677 | 0.825 |
| qwen3-1.7b | 0.839 | 0.955 |
| qwen3-4b | 0.882 | 0.961 |
| qwen2.5-coder-1.5b | 0.743 | 0.796 |
| granite-4.2-3b | 0.925 | 0.912 |

**wave-1 router** (out of sample: trained on wave 1 only; the wave-2 questions below were not used to fit it).

| requested mode -> accurate | n | quality gain | seconds added | model changed |
|---|---|---|---|---|
| synthetic high-stakes, flagged, from balanced | 128 | +0.031 (-0.010 to +0.076) | +1.3 s (-0.1 to +2.8) | 72% |
| synthetic high-stakes, flagged, from fast | 128 | +0.100 (+0.051 to +0.148)** | +6.4 s (+4.5 to +8.4) | 95% |
| graded benchmark questions, flagged, from balanced | 118 | +0.206 (+0.127 to +0.287)** | +28.5 s (+24.9 to +32.3) | 89% |
| graded benchmark questions, flagged, from fast | 118 | +0.358 (+0.265 to +0.450)** | +38.1 s (+34.3 to +42.0) | 99% |

On 4,000 graded wave-2 benchmark questions it escalates 2.9% (2.4% to 3.5%); averaged over all of that traffic, balanced mode spends +0.84 s more per request.

**shipped full-data router** (in sample: trained on every labelled question, so its quality numbers on benchmark questions are optimistic; seconds added and the share escalated are what it does).

| requested mode -> accurate | n | quality gain | seconds added | model changed |
|---|---|---|---|---|
| synthetic high-stakes, flagged, from balanced | 128 | +0.049 (+0.012 to +0.090)* | +1.4 s (+0.2 to +2.7) | 58% |
| synthetic high-stakes, flagged, from fast | 128 | +0.043 (+0.004 to +0.088) | +2.4 s (+0.7 to +4.0) | 75% |
| graded benchmark questions, flagged, from balanced | 118 | +0.256 (+0.170 to +0.341)** | +32.8 s (+28.4 to +37.1) | 89% |
| graded benchmark questions, flagged, from fast | 118 | +0.349 (+0.256 to +0.442)** | +38.2 s (+34.4 to +42.3) | 98% |

On 4,000 graded wave-2 benchmark questions it escalates 2.9% (2.4% to 3.5%); averaged over all of that traffic, balanced mode spends +0.97 s more per request.

## Limits

- Judge: qwen3-8b (Q4_K_M), the largest model that fit the 8 GB GPU share after the A10G box running a gpt-oss-20b round was lost. Its ratings are consistent (above) but it writes plainer requests than a 20B model, and some 'summarise the text I paste' requests omit the text.
- The high-consequence examples are written by a model; real traffic will phrase stakes differently. The threshold should be re-checked on logged production requests (the detector's score is logged with every route).
- Benchmark questions are mostly low-stakes, so the benchmark rows measure false alarms and cost more than benefit.
- Escalation spends seconds; it does not make a 4B model an expert. For the highest stakes the production design routes to a human or a larger hosted model (docs/production_design.md).
