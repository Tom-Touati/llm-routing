# Balanced mode: seconds vs normalised time

Validation predictions of the shipped artifact (n = 4,479; router trained on the inner training split). Normalised time: each model's time over the fastest model's time for the same question; balanced gives up at most k quality for each doubling of it (q - k log2 slowdown), which makes the same choices on any machine speed. Realised quality and reference-CPU seconds; differences against the shipped setting with 95% paired bootstrap intervals (* p < 0.05, ** p < 0.01). Without the hallucination penalty (not stored with the validation predictions). Held-out check on the never-used datasets: results_heldout.md.

Rule stated before looking: k = 0.11 (from the user's demo judgment: +0.10 quality and 5 points less hallucination risk are not worth 2.66x the wait).

| setting | quality | vs shipped | seconds | vs shipped | p90 s | geometric-mean s | geometric-mean slowdown | qwen3-0.6b | qwen3-1.7b | qwen3-4b | qwen2.5-coder-1.5b | granite-4.2-3b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped (lam = 0.0173 per second) | 0.566 |  | 10.4 |  | 18.5 | 7.9 | 2.81x | 18% | 42% | 18% | 10% | 12% |
| k = 0.03 per doubling | 0.664 | +0.099** | 25.2 | +14.8 | 53.7 | 18.3 | 6.48x | 0% | 1% | 88% | 0% | 11% |
| k = 0.05 per doubling | 0.661 | +0.095** | 23.4 | +13.0 | 51.9 | 16.0 | 5.67x | 0% | 8% | 74% | 4% | 13% |
| k = 0.07 per doubling | 0.630 | +0.064** | 18.9 | +8.5 | 48.3 | 11.3 | 3.98x | 8% | 21% | 48% | 10% | 13% |
| k = 0.09 per doubling | 0.593 | +0.027** | 14.6 | +4.2 | 37.2 | 8.2 | 2.91x | 15% | 35% | 24% | 13% | 13% |
| k = 0.10 per doubling | 0.572 | +0.007 | 12.3 | +1.9 | 28.8 | 7.2 | 2.55x | 20% | 38% | 16% | 14% | 13% |
| **k = 0.11 per doubling** | 0.527 | -0.038** | 10.1 | -0.3 | 24.4 | 5.7 | 2.03x | 32% | 39% | 9% | 15% | 6% |
| k = 0.13 per doubling | 0.474 | -0.091** | 7.6 | -2.8 | 19.5 | 4.3 | 1.54x | 54% | 29% | 4% | 12% | 0% |
| k = 0.15 per doubling | 0.451 | -0.115** | 6.7 | -3.7 | 17.0 | 3.8 | 1.36x | 65% | 24% | 1% | 10% | 0% |
| k = 0.20 per doubling | 0.390 | -0.175** | 4.5 | -5.9 | 9.4 | 3.0 | 1.06x | 92% | 4% | 0% | 4% | 0% |
| k = 0.30 per doubling | 0.379 | -0.186** | 4.1 | -6.3 | 8.9 | 2.9 | 1.02x | 98% | 0% | 0% | 1% | 0% |
| lam = 0.0050 per second | 0.646 | +0.080** | 19.4 | +9.0 | 34.7 | 15.5 | 5.48x | 0% | 19% | 69% | 1% | 11% |
| lam = 0.0100 per second | 0.615 | +0.049** | 14.8 | +4.4 | 26.5 | 11.5 | 4.05x | 4% | 37% | 42% | 6% | 10% |
| lam = 0.0173 per second | 0.566 | +0.000 | 10.4 | -0.0 | 18.5 | 7.9 | 2.80x | 18% | 42% | 18% | 10% | 12% |
| lam = 0.0250 per second | 0.523 | -0.043** | 8.3 | -2.1 | 14.5 | 6.5 | 2.29x | 29% | 39% | 12% | 12% | 9% |
| lam = 0.0300 per second | 0.506 | -0.060** | 7.5 | -2.9 | 13.2 | 5.9 | 2.08x | 36% | 35% | 10% | 13% | 7% |
| lam = 0.0400 per second | 0.479 | -0.087** | 6.4 | -4.0 | 10.8 | 5.0 | 1.77x | 45% | 32% | 6% | 14% | 4% |
| lam = 0.0600 per second | 0.433 | -0.133** | 5.2 | -5.2 | 9.6 | 3.9 | 1.38x | 63% | 23% | 1% | 13% | 0% |
| lam = 0.1000 per second | 0.402 | -0.164** | 4.6 | -5.8 | 9.2 | 3.3 | 1.17x | 80% | 13% | 0% | 7% | 0% |
| exploratory hybrid: k = 0.08 per doubling + 0.01 per second beyond 15 s | 0.576 | +0.010** | 11.2 | +0.8 | 21.7 | 7.9 | 2.80x | 16% | 40% | 19% | 13% | 12% |
| exploratory hybrid: k = 0.08 per doubling + 0.02 per second beyond 15 s | 0.558 | -0.007 | 10.0 | -0.4 | 17.7 | 7.4 | 2.60x | 22% | 35% | 16% | 14% | 14% |
| exploratory hybrid: k = 0.10 per doubling + 0.01 per second beyond 15 s | 0.536 | -0.030** | 9.0 | -1.4 | 18.1 | 6.1 | 2.16x | 28% | 41% | 5% | 14% | 12% |
| exploratory hybrid: k = 0.10 per doubling + 0.02 per second beyond 15 s | 0.520 | -0.046** | 8.1 | -2.3 | 15.5 | 5.7 | 2.01x | 33% | 36% | 3% | 15% | 12% |
| exploratory hybrid: k = 0.08 per doubling + 0.02 per second beyond 20 s | 0.584 | +0.019** | 11.7 | +1.2 | 22.2 | 8.2 | 2.89x | 15% | 37% | 24% | 14% | 11% |
| always qwen3-0.6b | 0.376 | -0.190** | 4.1 | -6.3 | 8.8 | 2.9 | 1.01x | 100% | 0% | 0% | 0% | 0% |
| always qwen3-1.7b | 0.539 | -0.027** | 10.6 | +0.2 | 23.2 | 7.4 | 2.61x | 0% | 100% | 0% | 0% | 0% |
| always qwen3-4b | 0.661 | +0.095** | 25.7 | +15.2 | 55.4 | 18.7 | 6.62x | 0% | 0% | 100% | 0% | 0% |
| always qwen2.5-coder-1.5b | 0.468 | -0.098** | 9.9 | -0.5 | 22.9 | 6.4 | 2.25x | 0% | 0% | 0% | 100% | 0% |
| always granite-4.2-3b | 0.595 | +0.029** | 33.4 | +23.0 | 84.3 | 22.0 | 7.79x | 0% | 0% | 0% | 0% | 100% |
