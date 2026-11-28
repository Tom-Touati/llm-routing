# Pre-registration (fill in and commit as reports/prereg.md BEFORE `run_experiments.py --stage test`)

Commit hash of the code/data used:
Date/time:

## Frozen choices (decided on train/val only)
- Arm pool (shipped):
- Router family + configuration (selected on validation AUC):
- Strongest deployable basic router (selected on validation AUC):
- Mode operating points: fitted on validation by modes_fit.py (no manual edits)
- Embedder:

## Primary claim and test
- Primary metric: normalised area under the quality-latency path curve on the locked test split,
  latency range = [cheapest single arm, most expensive non-thinking arm].
- Primary comparison: selected router vs strongest basic router (paired stratified bootstrap, B=1000).
- Success criterion: 95% CI of the AUC difference excludes 0.

## Secondary (Holm-corrected as a family)
- Quality at matched latency (each single arm's mean latency) vs strongest basic, paired sign-flip permutation test.
- Latency needed to match always-largest quality.
- Per-use-case win/tie/loss (reported, not used for the claim).
- Mode promises: fast >= 90% within budget; accurate and deep lead on their target dimension.

## Robustness (reported regardless of outcome)
- Repeated splits (4 extra seeds), leave-one-use-case-out, learning curve, shuffled-label control,
  label-source variants (auto-only, judge A, judge B), blind fresh set, head-to-head judged comparison,
  end-to-end CLI replay.
