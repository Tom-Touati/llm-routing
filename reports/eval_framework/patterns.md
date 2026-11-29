# Where the shipped router loses to topic routing

Descriptive analysis on the fresh test (1,584 questions), done after the pre-registered result; not a confirmatory test.

Dataset counts below come from 12 sampled questions per group. fine_resid_knn has the same flags (n=149, +0.114; n=118, +0.162), so this is not specific to clustering.

## 1. Balanced: the router downgrades 4B to 1.7B on everyday reasoning and recall questions, and the 1.7B occasionally slips

Of 188 swaps, 25 (13%) were harmful. Sampled harmful cases: mmlu 6, gsm8k 3, arc, ifeval, triviaqa 1 each; harmless: arc, mmlu, gsm8k 4 each. The groups match on density (0.68 vs 0.69) and predicted 4B-minus-1.7B gap (0.115 vs 0.119). The router was not confident the 1.7B was fine: it predicted the 4B about 0.11 better and downgraded anyway because balanced mode prices the extra seconds. The realised loss (+0.106) is close to that gap, and only `quality_loss` is flagged here, not `utility_loss`. The 1.7B's failures are ordinary slips.

- `gsm8k:2` ("increased the value of the house by 150%"). 4B: "80,000 × 2.5 = 200,000 … Answer: 70000" (1.0). 1.7B: "80,000 × 0.15 = 12,000 … Answer: 12,000" (0.0).
- `gsm8k:75` (each sandcastle level is half the one below). 4B: "Answer: 60" (1.0). 1.7B halves upward from the top: "Answer: 7.5" (0.0).
- `mmlu:2460` (predicate logic). 1.7B writes "(∀x)(Px ⊃ Sxj)", which is option D, then gives "Answer: C" (0.0). 4B: "Answer: D" (1.0).

Harmful and harmless cases look alike: the errors look like per-question noise, not a learnable pattern.

## 2. Fast: the router sends to the 0.6B questions where the 1.7B gets it right, mostly gsm8k and computational multiple choice

Of 115 swaps, 26 (23%) were harmful. Sampled harmful: gsm8k 7, ifeval 3, mmlu 1, arc 1; harmless: gsm8k 8, mmlu 2, arc 1, ifeval 1. Density (0.71 vs 0.70) and predicted gap (0.174 vs 0.183) are indistinguishable. The router predicted the 1.7B about 0.18 better (realised +0.167) and took the 0.6B to save time.

One visible behaviour: on multiple choice the 0.6B often answers with a bare letter in about a second. In the wider chosen=0.6B slice (quality and utility loss both flagged, +0.037), all 8 sampled mmlu failures are bare letters and 6 need computation (`mmlu:4275`, `1398`, `2266`, `2285`, `4404`, `5519`). Bare letters also succeed, so this is a weak signal. On gsm8k the 0.6B makes setup errors, and its final line sometimes contradicts its working.

- `mmlu:2266` (average of six test scores). 0.6B: "Answer: B. 77." (0.0). 1.7B: "468 / 6 = 78 … Answer: C" (1.0).
- `gsm8k:632`. 0.6B works out "16 + 19 + 10 = 45" and then writes "Answer: <number>55." (0.0). 1.7B: "Answer: 45" (1.0).
- `arc_challenge:CSZ_2009_8_CSZ20740` (harmless counterexample, 100 m at 2 m/s). 0.6B, bare letter: "Answer: B. 50 s." (1.0).

## 3. Why the router cannot separate the cases

Within a dataset, `pred_q` barely moves across very different questions (0.6B: 0.42–0.49 on sampled gsm8k, 0.39–0.51 on sampled mmlu). The predictions behave like cluster-level priors, so the loss reflects the cluster's average gap times the mode's latency price rather than mis-ranked individual questions. Why topic keeps the bigger model here is not visible in these files (the latency estimate is one candidate; not checked).

## Difficulty map (hard for every router)

- **finqa and triviaqa_nocontext:** both sampled finqa questions score 0 on all five models; 9 of 10 sampled triviaqa questions fail on every model. Capability limits.
- **hotpotqa_distractor and bfcl_v3_ast in accurate mode:** the waste comes from paying for the 4B (56–81 s) when the 0.6B was already right. Accurate mode working as designed.
- **Long questions:** the 4B sometimes loops. For example, on `wikitablequestions:nu-3234` it repeats a list of years for 127 s and scores 0.

One exception looks router-specific: the worst rows in fast/general_knowledge, fast/short and fast/sparse are the same short mmlu questions, where the router picked granite (about 85 s, long hedged answers) and topic picked the 1.7B. Granite is 2.5% of fast picks and no paired test flagged it; worth a direct check.

## Grading caveats

Judge and auto-graders agree 92.8% overall (kappa 0.85), unevenly by dataset (35–50 pairs each).
- **mmlu, gsm8k and arc: 100% agreement.** These drive both flagged swaps, so the losses there are not grader artifacts.
- **ifeval: 63% agreement.** The auto-grader is lenient (auto mean 0.54 vs judge 0.23), so the ifeval swap cases (1 balanced, 3 fast) are uncertain.
- **liquid_structured_extraction: 71%, lenient** (0.86 vs 0.50).
- **hotpotqa: 78%, strict** (0.57 vs 0.81); "Pakistan" against gold "Pakistani" scores 0 for every model. triviaqa is also strict on name forms ("Marx and Engels." scores 0).

## What would fix it (hypotheses, not results)

1. **Gap threshold.** In balanced mode, downgrade only when the predicted 4B-to-1.7B gap is below a threshold tuned on CV; report the latency given back.
2. **Uncertainty gate.** Do not downgrade when the gap varies widely across the nearest training neighbours or the cluster is small or heavily shrunk; test by splitting swap loss by that variance in CV.
3. **Computational multiple choice off the 0.6B.** Keep MC questions with numbers in the stem or options away from the 0.6B, or force it to reason first; test on the chosen=0.6B slice.
4. **Cascade.** Run the cheaper model and escalate on a cheap check (two samples disagree, final line contradicts the working); measure on gsm8k and mmlu in CV.
5. **Granite in fast mode.** Fix its latency estimate on short MC or exclude it from fast mode; rerun the paired fast utility test.
6. **Re-grade** ifeval, hotpotqa and extraction swap cases with the judge before counting them as router errors.

## Addendum (verified after the agent's write-up): fast mode picks granite exactly when its latency is under-predicted
The agent's lead "fast mode sends short mmlu questions to granite" checks out and has a mechanical cause. In fast mode
`cluster` chose granite-4.2-3b on 40 questions (26 mmlu, 7 arc): predicted latency 4.3 s on average, realised 41.9 s.
The new sanity check "predicted latency calibrated" shows it is selection, not a broken model: over all questions
granite's realised/predicted latency is 1.11 (fine), but on the questions fast mode chose it for it is **7.78**
(fine_resid_knn: same failure). A latency budget picks the arm whose length is most under-predicted: a winner's curse on
the latency side. Topic routing never picks granite in fast mode, so it does not show this.
Hypothesis to test: in budget modes use an upper quantile of predicted length (or the ridge length model of
reports/headroom/) instead of the point estimate, or exclude arms whose length prediction is unreliable.
