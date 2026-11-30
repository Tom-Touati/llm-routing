# Balanced mode on the fresh test (held out)

1,584 fresh-test questions (near-duplicates of training questions removed); the shipped router family trained on the fresh test's training split. Same candidates and measures as results.md; bootstrap stratified by use case (* p < 0.05, ** p < 0.01). Without the hallucination penalty.

| setting | quality | vs shipped | seconds | vs shipped | p90 s | geometric-mean s | geometric-mean slowdown | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen2.5-coder-1.5b | granite-4.2-3b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped (lam = 0.0173 per second) | 0.559 |  | 10.7 |  | 21.0 | 8.0 | 3.00x | 16% | 37% | 24% | 18% | 5% |
| k = 0.03 per doubling | 0.657 | +0.099** | 24.4 | +13.7 | 51.9 | 17.7 | 6.62x | 0% | 3% | 89% | 2% | 6% |
| k = 0.05 per doubling | 0.645 | +0.087** | 22.0 | +11.3 | 49.4 | 15.1 | 5.66x | 0% | 14% | 73% | 7% | 6% |
| k = 0.07 per doubling | 0.619 | +0.060** | 18.9 | +8.3 | 47.0 | 11.7 | 4.39x | 4% | 23% | 53% | 14% | 6% |
| k = 0.09 per doubling | 0.577 | +0.018* | 15.5 | +4.8 | 44.0 | 8.2 | 3.06x | 16% | 28% | 33% | 17% | 5% |
| k = 0.10 per doubling | 0.553 | -0.006 | 12.9 | +2.3 | 36.2 | 6.9 | 2.56x | 23% | 32% | 22% | 18% | 5% |
| **k = 0.11 per doubling** | 0.525 | -0.033** | 10.6 | -0.0 | 27.9 | 5.7 | 2.14x | 29% | 37% | 12% | 18% | 3% |
| k = 0.13 per doubling | 0.491 | -0.068** | 7.6 | -3.1 | 19.6 | 4.5 | 1.67x | 44% | 31% | 4% | 20% | 1% |
| k = 0.15 per doubling | 0.455 | -0.104** | 5.8 | -4.9 | 12.9 | 3.5 | 1.31x | 68% | 16% | 1% | 16% | 0% |
| k = 0.20 per doubling | 0.413 | -0.145** | 4.4 | -6.3 | 9.1 | 2.9 | 1.09x | 88% | 3% | 0% | 9% | 0% |
| k = 0.30 per doubling | 0.401 | -0.158** | 4.0 | -6.7 | 8.8 | 2.7 | 1.02x | 98% | 0% | 0% | 1% | 0% |
| lam = 0.0050 per second | 0.649 | +0.090** | 19.4 | +8.7 | 37.3 | 15.0 | 5.61x | 0% | 20% | 71% | 3% | 6% |
| lam = 0.0100 per second | 0.610 | +0.051** | 14.9 | +4.2 | 26.7 | 11.5 | 4.31x | 4% | 32% | 48% | 12% | 4% |
| lam = 0.0173 per second | 0.559 | +0.000 | 10.7 | +0.0 | 21.0 | 8.0 | 3.00x | 16% | 37% | 24% | 18% | 5% |
| lam = 0.0250 per second | 0.517 | -0.041** | 8.8 | -1.9 | 17.2 | 6.7 | 2.49x | 29% | 31% | 18% | 17% | 4% |
| lam = 0.0300 per second | 0.507 | -0.051** | 8.0 | -2.7 | 16.2 | 6.1 | 2.30x | 34% | 29% | 16% | 17% | 4% |
| lam = 0.0400 per second | 0.481 | -0.078** | 6.5 | -4.2 | 11.5 | 4.9 | 1.83x | 46% | 26% | 8% | 18% | 2% |
| lam = 0.0600 per second | 0.451 | -0.107** | 5.2 | -5.4 | 9.5 | 4.0 | 1.48x | 57% | 25% | 1% | 17% | 0% |
| lam = 0.1000 per second | 0.430 | -0.129** | 4.6 | -6.0 | 9.0 | 3.4 | 1.27x | 73% | 17% | 0% | 10% | 0% |
| exploratory hybrid: k = 0.08 per doubling + 0.01 per second beyond 15 s | 0.568 | +0.009 | 11.5 | +0.8 | 22.7 | 7.9 | 2.95x | 16% | 34% | 25% | 20% | 5% |
| exploratory hybrid: k = 0.08 per doubling + 0.02 per second beyond 15 s | 0.554 | -0.004 | 10.6 | -0.0 | 20.6 | 7.4 | 2.78x | 20% | 32% | 23% | 20% | 5% |
| exploratory hybrid: k = 0.10 per doubling + 0.01 per second beyond 15 s | 0.527 | -0.032** | 8.7 | -2.0 | 18.3 | 5.7 | 2.14x | 28% | 39% | 9% | 21% | 3% |
| exploratory hybrid: k = 0.10 per doubling + 0.02 per second beyond 15 s | 0.516 | -0.043** | 8.0 | -2.7 | 16.5 | 5.5 | 2.05x | 32% | 36% | 8% | 21% | 3% |
| exploratory hybrid: k = 0.08 per doubling + 0.02 per second beyond 20 s | 0.568 | +0.009 | 12.0 | +1.4 | 23.4 | 8.1 | 3.04x | 15% | 32% | 29% | 21% | 4% |
| always qwen3-0.6b | 0.395 | -0.163** | 4.0 | -6.7 | 8.7 | 2.7 | 1.02x | 100% | 0% | 0% | 0% | 0% |
| always qwen3-1.7b | 0.548 | -0.010 | 10.3 | -0.4 | 22.4 | 7.2 | 2.68x | 0% | 100% | 0% | 0% | 0% |
| always qwen3-4b | 0.657 | +0.098** | 25.5 | +14.8 | 54.2 | 18.7 | 6.98x | 0% | 0% | 100% | 0% | 0% |
| always qwen2.5-coder-1.5b | 0.487 | -0.071** | 10.0 | -0.7 | 23.0 | 6.2 | 2.34x | 0% | 0% | 0% | 100% | 0% |
| always granite-4.2-3b | 0.582 | +0.024 | 36.6 | +25.9 | 85.0 | 24.3 | 9.10x | 0% | 0% | 0% | 0% | 100% |
