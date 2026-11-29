# The shipped router: hallucination, the fast-mode penalty, and abstention (fresh test)

1584 fresh-test questions; 63% are checkable for hallucination (scripts/hallucination.py). Decisions as the CLI makes them.

| mode | quality | seconds | hallucination rate (checkable answers) | change from the penalty (95% CI) |
|---|---|---|---|---|
| fast | 0.460 | 6.3 | 21.5% |  |
| fast + hallucination penalty | 0.460 | 6.3 | 21.5% | hallucination +0.0% [+0.0%, +0.0%], quality +0.000 [+0.000, +0.000], +0.0 s |
| balanced | 0.558 | 11.1 | 21.1% |  |
| balanced + hallucination penalty | 0.575 | 12.2 | 20.2% | hallucination -0.9% [-1.6%, -0.2%], quality +0.017 [+0.011, +0.024], +1.1 s |
| accurate | 0.658 | 25.4 | 16.5% |  |
| accurate + hallucination penalty | 0.656 | 25.6 | 16.5% | hallucination +0.0% [+0.0%, +0.0%], quality -0.001 [-0.003, +0.000], +0.2 s |

## Abstention: decline the questions the router is least sure of

Accuracy and hallucination rate on the questions still answered; in brackets, declining the same share at random.

| mode | declined | accuracy on answered | hallucination on answered | share of all hallucinations avoided |
|---|---|---|---|---|
| fast, decline by low predicted quality | 0% | 0.460 | 21.5% | 0% |
| fast, decline by low predicted quality | 5% | 0.478 (0.460) | 21.7% (21.5%) | 1% |
| fast, decline by low predicted quality | 10% | 0.493 (0.460) | 22.5% (21.6%) | 3% |
| fast, decline by low predicted quality | 20% | 0.515 (0.460) | 24.4% (21.5%) | 9% |
| fast, decline by low predicted quality | 30% | 0.534 (0.460) | 26.1% (21.5%) | 17% |
| fast, decline by high hallucination risk | 0% | 0.460 | 21.5% | 0% |
| fast, decline by high hallucination risk | 5% | 0.468 (0.460) | 18.5% (21.5%) | 20% |
| fast, decline by high hallucination risk | 10% | 0.481 (0.460) | 14.3% (21.5%) | 43% |
| fast, decline by high hallucination risk | 20% | 0.476 (0.460) | 11.2% (21.6%) | 60% |
| fast, decline by high hallucination risk | 30% | 0.469 (0.459) | 9.5% (21.5%) | 70% |
| fast + penalty, decline by low predicted quality | 0% | 0.460 | 21.5% | 0% |
| fast + penalty, decline by low predicted quality | 5% | 0.478 (0.460) | 21.7% (21.5%) | 1% |
| fast + penalty, decline by low predicted quality | 10% | 0.493 (0.460) | 22.5% (21.5%) | 3% |
| fast + penalty, decline by low predicted quality | 20% | 0.515 (0.460) | 24.4% (21.6%) | 9% |
| fast + penalty, decline by low predicted quality | 30% | 0.534 (0.460) | 26.1% (21.6%) | 17% |
| fast + penalty, decline by high hallucination risk | 0% | 0.460 | 21.5% | 0% |
| fast + penalty, decline by high hallucination risk | 5% | 0.468 (0.460) | 18.5% (21.5%) | 20% |
| fast + penalty, decline by high hallucination risk | 10% | 0.481 (0.460) | 14.3% (21.6%) | 43% |
| fast + penalty, decline by high hallucination risk | 20% | 0.476 (0.459) | 11.2% (21.6%) | 60% |
| fast + penalty, decline by high hallucination risk | 30% | 0.469 (0.460) | 9.5% (21.6%) | 70% |
| balanced, decline by low predicted quality | 0% | 0.558 | 21.1% | 0% |
| balanced, decline by low predicted quality | 5% | 0.568 (0.558) | 21.0% (21.2%) | 8% |
| balanced, decline by low predicted quality | 10% | 0.581 (0.558) | 21.5% (21.1%) | 13% |
| balanced, decline by low predicted quality | 20% | 0.590 (0.558) | 24.5% (21.2%) | 19% |
| balanced, decline by low predicted quality | 30% | 0.605 (0.558) | 29.5% (21.1%) | 24% |
| balanced, decline by high hallucination risk | 0% | 0.558 | 21.1% | 0% |
| balanced, decline by high hallucination risk | 5% | 0.572 (0.558) | 18.3% (21.2%) | 20% |
| balanced, decline by high hallucination risk | 10% | 0.585 (0.558) | 15.7% (21.2%) | 36% |
| balanced, decline by high hallucination risk | 20% | 0.587 (0.558) | 11.7% (21.2%) | 57% |
| balanced, decline by high hallucination risk | 30% | 0.586 (0.558) | 9.7% (21.1%) | 67% |
| balanced + penalty, decline by low predicted quality | 0% | 0.575 | 20.2% | 0% |
| balanced + penalty, decline by low predicted quality | 5% | 0.587 (0.575) | 20.2% (20.2%) | 7% |
| balanced + penalty, decline by low predicted quality | 10% | 0.592 (0.575) | 20.5% (20.2%) | 13% |
| balanced + penalty, decline by low predicted quality | 20% | 0.604 (0.575) | 23.8% (20.2%) | 17% |
| balanced + penalty, decline by low predicted quality | 30% | 0.620 (0.577) | 28.5% (20.2%) | 22% |
| balanced + penalty, decline by high hallucination risk | 0% | 0.575 | 20.2% | 0% |
| balanced + penalty, decline by high hallucination risk | 5% | 0.587 (0.575) | 17.0% (20.2%) | 22% |
| balanced + penalty, decline by high hallucination risk | 10% | 0.597 (0.576) | 13.7% (20.2%) | 42% |
| balanced + penalty, decline by high hallucination risk | 20% | 0.598 (0.575) | 10.6% (20.2%) | 59% |
| balanced + penalty, decline by high hallucination risk | 30% | 0.597 (0.576) | 8.4% (20.1%) | 70% |
| accurate, decline by low predicted quality | 0% | 0.658 | 16.5% | 0% |
| accurate, decline by low predicted quality | 5% | 0.659 (0.657) | 16.9% (16.5%) | 4% |
| accurate, decline by low predicted quality | 10% | 0.658 (0.658) | 18.5% (16.5%) | 4% |
| accurate, decline by low predicted quality | 20% | 0.660 (0.658) | 21.9% (16.4%) | 8% |
| accurate, decline by low predicted quality | 30% | 0.674 (0.657) | 26.0% (16.5%) | 14% |
| accurate, decline by high hallucination risk | 0% | 0.658 | 16.5% | 0% |
| accurate, decline by high hallucination risk | 5% | 0.675 (0.658) | 12.6% (16.5%) | 29% |
| accurate, decline by high hallucination risk | 10% | 0.689 (0.657) | 9.1% (16.5%) | 52% |
| accurate, decline by high hallucination risk | 20% | 0.688 (0.657) | 6.8% (16.5%) | 66% |
| accurate, decline by high hallucination risk | 30% | 0.683 (0.657) | 6.2% (16.5%) | 71% |

## The CLI's warning (chosen model's hallucination risk >= 0.18, the top 10% on training questions)

| mode | answers warned | hallucination: warned / not warned | accuracy: warned / not warned | share of all hallucinations warned |
|---|---|---|---|---|
| fast | 25% | 51% / 10% | 0.42 / 0.47 | 65% |
| balanced (as shipped, with penalty) | 13% | 60% / 13% | 0.42 / 0.60 | 47% |
| accurate | 10% | 63% / 9% | 0.36 / 0.69 | 52% |
