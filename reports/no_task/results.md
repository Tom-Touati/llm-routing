# No-task messages: small talk goes to the fastest model

Messages like "i love toast", "thanks!" or "good morning" ask for no task. The router's training data holds only tasks, so such messages sat far from every labelled question and were routed with caution, often to Qwen3-4B. This round: a qwen3-8b judge wrote no-task messages and matched hard negatives (short real tasks on the same topics and in the same tone); all five models replied to the no-task messages; the judge graded the replies; a detector on the router's own embedding flags no-task messages. * p < 0.05, ** p < 0.01.

## Data

- 491 no-task messages and 363 hard negatives over 10 kinds x 6 styles, deduplicated, split 80/20 by a hash of the text; plus 6,000 ordinary benchmark questions (half development, half test).
- Judge consistency on the replies (rubric levels in both orders): exact agreement 48%, within one point 95% (n = 2,455 reply pairs).

## Replies to no-task messages (judge score 0-1, reference CPU seconds)

| model | quality | answer tokens | seconds |
|---|---|---|---|
| qwen3-0.6b | 0.737 | 16 | 1.1 |
| qwen3-1.7b | 0.544 | 34 | 4.1 |
| qwen3-4b | 0.729 | 16 | 5.6 |
| qwen2.5-coder-1.5b | 0.655 | 23 | 2.5 |
| granite-4.2-3b | 0.662 | 32 | 7.3 |

Qwen3-0.6B vs Qwen3-4B on the same 491 messages: quality +0.008 [-0.024, +0.041] (p = 0.619), 4.5 s faster per message [4.3, 4.6].

## Detector

Logistic regression on the bge-small embedding, C = 10.0, chosen by 5-fold out-of-fold average precision on development data. **Requirement: at most 1% of ordinary benchmark questions and at most 2% of look-alike real tasks taken for small talk (5-fold out-of-fold scores on development data)**; the threshold is the stricter of the two; threshold 0.653. Checked once on the held-out test split.

| held-out test | detector |
|---|---|
| AUROC | 1.000 (1.000 to 1.000); a word-count/verb rule: 0.989, gain +0.011** |
| no-task messages caught (n = 96) | **99.0%** (96.5% to 100.0%) |
| hard negatives taken for small talk (n = 63) | 3.2% (0.0% to 8.3%) |
| ordinary benchmark questions taken for small talk (n = 3,000) | 0.1% (0.0% to 0.2%) |

Recall by kind: chitchat 100%, compliment 100%, farewell 100%, feeling 100%, filler 89%, greeting 100%, opinion 100%, reaction 100%, smalltalk_work 100%, thanks 100%.

Checks: "i love toast" P = 0.98 (flagged); "good morning!" P = 0.99 (flagged); "thanks!!" P = 0.97 (flagged); "toast recipe?" P = 0.37 (not flagged); "ok" P = 1.00 (flagged); "lol that's great" P = 1.00 (flagged); "what's the capital of Canada?" P = 0.00 (not flagged); "thanks, now summarise this: the meeting moved to Friday." P = 0.78 (flagged).

## Policy

if P(no task) >= threshold: answer with the fastest model (qwen3-0.6b) whatever the mode, except deep. On the graded no-task messages, Qwen3-0.6B's replies score +0.008 against Qwen3-4B's (p = 0.62: no detectable quality cost) and arrive 4.5 s sooner.
- Without the detector, the shipped fast mode sends 96 held-out no-task messages to: qwen3-1.7b 99%, qwen3-4b 1%.
- Without the detector, the shipped balanced mode sends 96 held-out no-task messages to: qwen3-1.7b 38%, qwen3-4b 62%.

## Limits

- The messages are written by a model; real small talk is more varied. The threshold should be rechecked on logged production messages.
- The judge is Qwen3-8B (the share of the GPU did not fit a larger one); its two rubric orders agree exactly on about half the replies and within one point on almost all.
- A pleasantry followed by a short task ("thanks, now summarise this: <one line>") can still be taken for small talk; the fastest model then answers a small task, which costs little, but real traffic should be checked.
