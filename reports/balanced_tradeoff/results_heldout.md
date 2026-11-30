# Balanced mode on the never-used datasets (held out)

3,335 questions from the seven never-used datasets (near-duplicates of labelled questions removed); the shipped router family trained on every labelled question (waves 1-3). Same candidates and measures as results.md; bootstrap stratified by dataset (* p < 0.05, ** p < 0.01). Without the hallucination penalty.

| setting | quality | vs shipped | seconds | vs shipped | p90 s | geometric-mean s | geometric-mean slowdown | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen2.5-coder-1.5b | granite-4.2-3b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped (lam = 0.0173 per second) | 0.726 |  | 10.3 |  | 17.6 | 7.2 | 5.12x | 0% | 46% | 28% | 8% | 18% |
| k = 0.03 per doubling | 0.778 | +0.052** | 16.2 | +5.9 | 23.8 | 13.6 | 9.72x | 0% | 0% | 87% | 0% | 13% |
| k = 0.05 per doubling | 0.768 | +0.042** | 15.6 | +5.4 | 23.6 | 12.4 | 8.89x | 0% | 6% | 78% | 0% | 16% |
| k = 0.07 per doubling | 0.742 | +0.016** | 12.8 | +2.5 | 20.7 | 8.8 | 6.29x | 0% | 26% | 53% | 3% | 18% |
| k = 0.09 per doubling | 0.707 | -0.019** | 9.7 | -0.6 | 19.3 | 5.9 | 4.22x | 3% | 44% | 25% | 10% | 19% |
| k = 0.10 per doubling | 0.683 | -0.043** | 8.3 | -2.0 | 17.6 | 4.8 | 3.42x | 8% | 49% | 13% | 11% | 19% |
| **k = 0.11 per doubling** | 0.666 | -0.060** | 7.8 | -2.5 | 17.5 | 4.2 | 3.01x | 17% | 46% | 10% | 9% | 19% |
| k = 0.13 per doubling | 0.630 | -0.096** | 5.2 | -5.1 | 11.9 | 2.6 | 1.89x | 46% | 36% | 4% | 6% | 7% |
| k = 0.15 per doubling | 0.598 | -0.128** | 3.1 | -7.1 | 7.5 | 1.9 | 1.34x | 69% | 24% | 1% | 5% | 0% |
| k = 0.20 per doubling | 0.562 | -0.164** | 2.3 | -8.0 | 4.3 | 1.5 | 1.04x | 93% | 3% | 0% | 3% | 0% |
| k = 0.30 per doubling | 0.550 | -0.176** | 2.1 | -8.1 | 3.8 | 1.4 | 1.02x | 98% | 0% | 0% | 2% | 0% |
| lam = 0.0050 per second | 0.775 | +0.049** | 16.5 | +6.3 | 24.4 | 13.7 | 9.78x | 0% | 0% | 85% | 0% | 15% |
| lam = 0.0100 per second | 0.755 | +0.029** | 15.0 | +4.7 | 22.8 | 11.8 | 8.43x | 0% | 10% | 67% | 4% | 19% |
| lam = 0.0173 per second | 0.726 | +0.000 | 10.3 | -0.0 | 17.6 | 7.2 | 5.12x | 0% | 46% | 28% | 8% | 18% |
| lam = 0.0250 per second | 0.709 | -0.016** | 7.4 | -2.9 | 14.6 | 5.8 | 4.12x | 8% | 49% | 23% | 9% | 11% |
| lam = 0.0300 per second | 0.700 | -0.026** | 6.9 | -3.4 | 14.3 | 5.3 | 3.81x | 13% | 48% | 20% | 7% | 11% |
| lam = 0.0400 per second | 0.669 | -0.057** | 5.4 | -4.9 | 11.3 | 4.2 | 3.02x | 24% | 50% | 11% | 5% | 9% |
| lam = 0.0600 per second | 0.644 | -0.082** | 3.6 | -6.6 | 6.1 | 3.0 | 2.16x | 35% | 51% | 0% | 9% | 4% |
| lam = 0.1000 per second | 0.612 | -0.114** | 3.1 | -7.1 | 5.8 | 2.4 | 1.73x | 50% | 34% | 0% | 16% | 0% |
| exploratory hybrid: k = 0.08 per doubling + 0.01 per second beyond 15 s | 0.717 | -0.009** | 10.6 | +0.3 | 17.9 | 6.8 | 4.90x | 1% | 42% | 28% | 8% | 20% |
| exploratory hybrid: k = 0.08 per doubling + 0.02 per second beyond 15 s | 0.715 | -0.011** | 9.9 | -0.4 | 17.6 | 6.6 | 4.70x | 1% | 46% | 24% | 9% | 19% |
| exploratory hybrid: k = 0.10 per doubling + 0.01 per second beyond 15 s | 0.679 | -0.046** | 7.6 | -2.7 | 16.9 | 4.5 | 3.22x | 9% | 55% | 4% | 12% | 19% |
| exploratory hybrid: k = 0.10 per doubling + 0.02 per second beyond 15 s | 0.674 | -0.052** | 6.5 | -3.7 | 11.6 | 4.2 | 3.00x | 11% | 58% | 3% | 12% | 16% |
| exploratory hybrid: k = 0.08 per doubling + 0.02 per second beyond 20 s | 0.715 | -0.011** | 11.5 | +1.2 | 19.0 | 7.2 | 5.14x | 1% | 38% | 32% | 7% | 22% |
| always qwen3-0.6b | 0.547 | -0.179** | 2.1 | -8.2 | 3.6 | 1.4 | 1.01x | 100% | 0% | 0% | 0% | 0% |
| always qwen3-1.7b | 0.701 | -0.025** | 5.2 | -5.1 | 8.4 | 4.2 | 2.99x | 0% | 100% | 0% | 0% | 0% |
| always qwen3-4b | 0.803 | +0.077** | 15.6 | +5.4 | 22.7 | 13.7 | 9.78x | 0% | 0% | 100% | 0% | 0% |
| always qwen2.5-coder-1.5b | 0.629 | -0.097** | 4.6 | -5.7 | 10.6 | 2.9 | 2.10x | 0% | 0% | 0% | 100% | 0% |
| always granite-4.2-3b | 0.726 | -0.000 | 30.5 | +20.2 | 84.3 | 19.7 | 14.10x | 0% | 0% | 0% | 0% | 100% |
