# Pre-registration: fresh held-out test (second labelling wave)

Written and committed before any label of the second wave exists (labels land in runs/labels_more/;
check `git log` for this file against the first label timestamp there). The first pre-registered test
(reports/prereg.md, result in reports/test/) stays the reported primary result of the original study;
this is a second, independent confirmation test of routers developed afterwards.

## Why a second test
After the first test, development continued with error analysis and new router families, all scored
by 5-fold grouped cross-validation over every first-wave prompt (scripts/cv_lab.py, reports/cv/).
That makes the first test split development data, so any new claim needs prompts nobody has looked at.

## Data
- Prompts: data/benchmark_more.jsonl, built by scripts/build_more.py from the 16 auto-graded sources only
  (no judge), excluding every first-wave prompt. The first N rows (data/more_ids_<N>.txt) are labelled,
  N = 4,000 (data/more_ids_4000.txt, committed), fixed from the first wave's measured GPU throughput.
- Split: data/more_split.json, a hash of the prompt id alone (seed 31, 50/50 within each source):
  `fresh_test` vs `train`. Committed with this file.
- Arms, generation settings and graders: identical to the first wave (configs/models.yaml, five main arms).
- Quality: auto-graders only (`auto_only`). Latency: measured CPU profile, artifacts/cpu_profile.json.
- Training data for the test: every first-wave auto-graded prompt + second-wave `train` prompts.
  Fresh-test prompts that are near-duplicates (bge-small cosine >= 0.95) of any training prompt are dropped.

## Comparison (exactly one primary)
- Rival: `topic_trained` (trained topic classifier + per-topic table), tuned on validation exactly as before.
- Candidate: `fine_resid_knn`, chosen from the cross-validated results (reports/cv/cv5_all/results.md) before any
  second-wave label exists: topic routing over the 20 task types (classifier on the question embedding, each task
  type's table row shrunk toward its topic's row), plus the similarity-weighted residuals of the question's nearest
  training neighbours, shrunk by effective neighbour count (src/llm_router/routers/residual.py). Grid: k in {32, 96},
  shrink in {8, 32}, tuned on validation.
- Why this one: best single family in 5-fold CV over all 2,886 first-wave prompts, +0.0099 AUC vs topic_trained,
  95% CI [+0.0046, +0.0152]. Averaged blends were no better (+0.0103), so the simpler router is the candidate.
  It was picked among ~15 families on the same CV data, so the CV number is optimistic; that is what this test is for.
- Tuning: each family's grid is tuned on a validation split of the training data (split_assign seed 14,
  18%), then refit on all training data. Same code path as the first test (`run_comparison`).
- Metric: path AUC of the latency-quality curve over the lam sweep, on the fresh test.
- Statistic: stratified (by use case) paired bootstrap, B = 2000, of the AUC difference candidate - rival.
- Decision: "beats topic routing" if the 95% CI lies entirely above 0. Reported whatever the outcome.

## Expected effect and power (stated in advance)
CV learning curve (reports/cv/lc_*): the gain over topic_trained grows ~+0.0035 AUC per doubling of training data
(resid_ridge +0.0000 / +0.0033 / +0.0069 at ~580 / ~1,150 / ~2,300 training prompts). With N = 4,000 second-wave prompts
the test trains on ~4,900 prompts (expected gain ~+0.012) and evaluates on ~2,000 (expected 95% CI half-width ~0.005).
A null result is possible and will be reported as such.

## Secondary (descriptive, not part of the decision)
`fine_resid_knn` vs `fine_topic` (is the gain more than a finer taxonomy?); other families from reports/cv/ on the same fresh test; per-use-case differences; latency to match the
best single arm; the learning curve over the amount of second-wave training data (scripts/fresh_test.py --learning-curve).

Command: `python scripts/fresh_test.py --candidate fine_resid_knn --secondary fine_topic fine_resid_ridge resid_ridge resid_knn cluster knn --B 2000`

## Amendment 1 (2026-11-29 09:05 UTC, committed while runs/labels_more/ does not exist; no second-wave label seen)
Prompted by review from the parallel session. Nothing above is removed; the primary comparison is unchanged.

1. **Stronger rival, pre-declared key secondary.** `fine_resid_knn` vs `fine_topic` (the same 20-type
   classifier and hierarchically smoothed table, no residuals), same statistic and decision rule as the primary,
   reported next to it. In development CV it was +0.0058 (0.0099 - 0.0041). "Beats topic routing at its
   strongest" is claimed only if this CI is also above 0; otherwise the honest summary is "the gain over
   8-topic routing comes from a finer task taxonomy".
2. **Near-template split, pre-declared secondary.** The fresh test is split by each prompt's maximum cosine
   similarity (bge-small) to any training prompt: >= 0.91 vs < 0.91 (the top-quartile boundary in development CV).
   The candidate-minus-topic_trained gain is reported on each part. Leave-one-source-out CV (reports/cv/loso)
   is reported as the out-of-distribution check.
3. **Scope.** The fresh test is the same distribution as the first wave (same 16 sources), new items. It is
   not a generalisation test to new kinds of request (that is what leave-one-source-out and the blind fresh set are for).
4. **Labelling of development results.** The development CV (reports/cv/) includes the original test items and
   was used to choose the candidate. It is development evidence, never confirmation; reports call it
   "development CV, includes the original test items".
5. **Multiplicity.** Before choosing the candidate, development CV scored 15 router families (no_routing, topic_trained,
   topic_gold, knn, cluster, topic_plus, mlp, resid_knn, resid_ridge, resid_mlp, resid_gbm, stack, fine_topic,
   fine_resid_ridge, fine_resid_knn), each with its own validation-tuned grid (2-16 configurations), plus 3 averaged blends.
   The candidate was the best single family; the reader should discount its CV gain for that selection.

## Amendment 2 (2026-11-29 09:42 UTC, still no second-wave label; the research instance is unreachable)
Rule for N if the GPU returns late (outcome-independent): N = min(4,000, the largest multiple of 500 that the first
wave's measured throughput, about 1,900 prompts per hour across the five arms, can label before 11:55 UTC). The labelled ids are always
the first N rows of data/benchmark_more.jsonl (a balanced prefix by construction), and the 50/50 split in
data/more_split.json is unchanged. If N < 1,500 the fresh test is not run (too little power to be informative) and
the development CV stays the only, exploratory, evidence.

## Amendment 3 (2026-11-29 13:20 UTC, still no second-wave label: runs/labels_more/ does not exist)
The research instance came back as a new g4dn.xlarge (T4) at about 13:10 UTC, after amendment 2's 11:55 UTC cut-off,
so amendment 2 alone would mean N = 0 and no fresh test. The cut-off was tied to the session's original time budget,
not to any data. The work continues on a shared GPU queue, so N is now fixed at **4,000** (data/more_ids_4000.txt,
unchanged), with no time cut-off. If labelling is stopped early, only prompts labelled by all five arms are used and
the N < 1,500 rule of amendment 2 still applies. Nothing else changes: same candidate, rival, split, secondaries,
statistic and decision rule. This is outcome-independent: no second-wave label exists when it is written.
Operational only (no effect on labels): scripts/label_more.sh now downloads each arm just before its run and
deletes it afterwards, because the disk is shared.

A parallel claim on the same fresh_test split (reports/prereg_answer_space.md, by the parallel session) is a separate
pre-registration; it does not change this one's primary comparison.
