# Thresholds chosen from an accepted error rate (balanced mode)

Each threshold: chosen on validation data as the least restrictive setting whose error rate meets the requirement with a safety margin (upper end of a 90% bootstrap interval), then checked on the 1,584 held-out fresh-test questions. See the docstring of scripts/thresholds_by_requirement.py.

## A. Small-model margin: errors caused by choosing too small a model

| accepted downgrade errors | margin chosen | validation rate | held-out rate | met? | held-out quality · seconds |
|---|---|---|---|---|---|
| <= 15% of questions | 0.06 | 12.8% | 11.0% | yes | 0.602 · 14.4 |
| <= 12% of questions | 0.15 | 10.2% | 6.8% | yes | 0.624 · 17.1 |
| <= 10% of questions | 0.25 | 7.9% | 4.7% | yes | 0.631 · 19.4 |
| <= 8% of questions | 0.30 | 5.3% | 3.4% | yes | 0.635 · 20.7 |

No margin: 15.8% downgrade errors on the held-out test.

## B. Hallucination warning: hallucinations among answers shown without a warning

| accepted hallucination rate | risk threshold | warned (validation / held-out) | unwarned hallucination (validation / held-out) | met? | held-out accuracy of unwarned answers |
|---|---|---|---|---|---|
| <= 15% | 0.200 | 5% / 8% | 12.3% / 14.1% | yes | 0.600 |
| <= 12% | 0.169 | 14% / 19% | 9.8% / 9.7% | yes | 0.607 |
| <= 10% | 0.142 | 27% / 41% | 7.7% / 6.6% | yes | 0.604 |
| <= 8% | 0.117 | 40% / 54% | 5.2% / 4.4% | yes | 0.612 |

Without any warning: 19.1% of answers hallucinated (checkable questions, held-out).
