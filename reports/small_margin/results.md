# A stricter threshold for the smallest models (fresh test, exploratory)

Margin d subtracted from the predicted quality of the small models; d chosen on validation (inner split of the training data), reported on the 1,584 fresh-test questions. See the docstring of scripts/small_margin.py.

Validation AUC by margin: 0.6B only: 0.00→0.6128, 0.02→0.6130, 0.04→0.6128, 0.06→0.6129, 0.08→0.6128, 0.10→0.6122, 0.15→0.6111, 0.20→0.6104; all under 2B: 0.00→0.6128, 0.02→0.6119, 0.04→0.6099, 0.06→0.6084, 0.08→0.6065, 0.10→0.6048, 0.15→0.6009, 0.20→0.5989

| router | AUC (all speeds) | gain vs no margin (95% CI) | fast: quality · s · in 11.8 s · harmful small picks | balanced: quality · s · harmful small picks | accurate: quality · s |
|---|---|---|---|---|---|
| no margin | 0.6075 |  | 0.466 · 7.0 · 90% · 30.0% | 0.575 · 11.8 · 15.8% | 0.657 · 25.6 |
| 0.6B only, margin 0.02 (chosen on validation) | 0.6074 | -0.0001 [-0.0005, +0.0004] | 0.466 · 7.0 · 90% · 30.0% | 0.579 · 12.2 · 15.3% | 0.657 · 25.6 |
| 0.6B only, margin 0.05 | 0.6072 | -0.0003 [-0.0011, +0.0005] | 0.466 · 7.0 · 90% · 30.1% | 0.585 · 12.7 · 14.5% | 0.657 · 25.6 |
| 0.6B only, margin 0.10 | 0.6070 | -0.0004 [-0.0017, +0.0010] | 0.466 · 7.0 · 90% · 30.1% | 0.587 · 13.0 · 14.3% | 0.657 · 25.6 |
| all under 2B, margin 0.05 | 0.6070 | -0.0005 [-0.0018, +0.0009] | 0.466 · 7.1 · 90% · 29.9% | 0.597 · 13.9 · 11.9% | 0.657 · 25.6 |
| all under 2B, margin 0.10 | 0.6050 | -0.0025 [-0.0048, -0.0002] | 0.466 · 7.1 · 90% · 29.9% | 0.615 · 15.8 · 8.6% | 0.657 · 25.6 |

Calibration of Qwen3-0.6B when the router chose it (no margin), predicted vs realised quality: fast: 0.37 vs 0.38; balanced: 0.43 vs 0.43
