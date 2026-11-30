# Calibrating the quality-latency trade-off

*Compiled 2026-11-30. **[ours]** marks our own inference or arithmetic, not a finding from a source. Notation: q = predicted P(correct), t = predicted wait, t_f = the fastest model's wait for the same message, κ = quality given up per doubling of the wait.*

## 0. Where we stand

- **The demo case pins down one point.** The 4B gives +0.10 for 2.7x the wait. The rule q − κ·log2(t/t_f) takes that only if κ < 0.10/log2(2.7) = 0.07. The user said no, so κ > 0.07 **[ours]**.
- **Our knee comes from the pool, not the user.** `serve/timing.py::_knee` takes the argmax of q_norm − t_norm on a min-max-normalised curve. That gives λ = Δq_range/Δt_range **[ours]**.
- **A per-second λ prices doublings unevenly.** At λ = 0.017, doubling a 3 s wait costs 0.05; doubling a 30 s wait costs 0.51 **[ours]**.

## 1. How routing papers set the operating point

| Work | Knob | Operating point |
|---|---|---|
| RouteLLM ([paper](https://arxiv.org/abs/2406.18665), [README](https://github.com/lm-sys/RouteLLM)) | Threshold on P(strong wins) | **Budget:** `--strong-model-pct` sets the share of calls to the strong model, calibrated on Arena data. The README says to recalibrate on your own queries. |
| Hybrid LLM ([arXiv:2404.14618](https://arxiv.org/abs/2404.14618)) | Threshold on predicted quality gap | **Operator target**, "tuned dynamically at test time". Up to 40% fewer large-model calls. |
| FrugalGPT ([arXiv:2305.05176](https://arxiv.org/abs/2305.05176)) | Cascade acceptance thresholds | **Budget:** maximise performance with expected cost ≤ b *(as later work describes it; not re-read)*. Up to 98% cost cut at GPT-4 quality. |
| RouterBench ([arXiv:2403.12031](https://arxiv.org/abs/2403.12031)) | λ·P − cost (λ = willingness to pay) | **Sweep:** curves over λ, summarised by AIQ, the area under the convex hull over [c_min, c_max]. |
| AutoMix ([arXiv:2310.12963](https://arxiv.org/abs/2310.12963)) | POMDP reward P − λC | **User:** λ "according to user preferences". Scored by IBC, quality gained per unit cost. |
| Cascade routing ([arXiv:2410.10347](https://arxiv.org/abs/2410.10347)) | q − λ·cost, proved optimal | **Budget:** binary search for λ on validation data. |
| MixLLM ([arXiv:2502.18482](https://arxiv.org/abs/2502.18482)) | λ-weighted quality and cost, plus uncertainty, − β·e^{γ(w − ξτ)} | **Sweep** of λ over 1e-6 to 1e6. The latency term is exponential in the wait w against a tolerance τ = 30 s. |
| CARROT ([arXiv:2502.03261](https://arxiv.org/abs/2502.03261)) | μ-weighted predicted risks | **Sweep or user:** μ changes without refitting and traces the Pareto front. |
| BEST-Route ([arXiv:2506.22716](https://arxiv.org/abs/2506.22716)) | Model plus number of best-of-n samples | **Quality threshold.** Up to 60% cost cut, under 1% quality drop. |
| OmniRouter ([arXiv:2502.20576](https://arxiv.org/abs/2502.20576)), PROTEUS ([arXiv:2601.19402](https://arxiv.org/abs/2601.19402)) | Lagrangian dual | **Constraint:** a quality target or budget. PROTEUS takes an accuracy floor at run time. |
| RouterWise ([arXiv:2604.10907](https://arxiv.org/abs/2604.10907)), BEAR ([arXiv:2607.18253](https://arxiv.org/abs/2607.18253)), HW-Router ([arXiv:2608.14575](https://arxiv.org/abs/2608.14575)) | Latency SLO | **SLO:** maximise quality within a latency target. BEAR counts only answers within their time-to-first-token (TTFT) target. |
| TREACLE ([arXiv:2404.13082](https://arxiv.org/abs/2404.13082)), PILOT ([arXiv:2508.21141](https://arxiv.org/abs/2508.21141)), LLM Bandit ([arXiv:2502.02743](https://arxiv.org/abs/2502.02743)) | RL, bandit with knapsack, preference at inference | **Budget or user:** a stated cost or latency limit, or a preference per query. |

**Takeaway:** Papers use a budget or target turned into λ (the most common), a swept curve, or a λ set by the user. None we found treats a knee as a preference, uses a log-latency penalty, or measures the rate from users **[ours]**.

## 2. How people perceive waiting

| Evidence | Finding |
|---|---|
| [Nielsen](https://www.nngroup.com/articles/response-times-3-important-limits/) (after Miller 1968, Card et al. 1991) | At 0.1 s a response feels instant, at 1 s the flow of thought holds, and 10 s is the most that keeps attention. Past 10 s, users turn to other work and need a progress indicator and a way to stop. |
| Weber's law for time ([Gibbon 1977](https://doi.org/10.1037/0033-295X.84.3.279), [Grondin 2010](https://doi.org/10.3758/APP.72.3.561)) | Timing error grows in proportion to duration, so people compare durations by ratio. The law holds only roughly; violations are reported at intervals of 2 s or less. |
| [Zauberman et al. 2009](https://doi.org/10.1509/jmkr.46.4.543) | Perceived length of future durations grows more slowly than real length (concave). |
| Log QoE (WQL: [Reichl et al. 2010](https://doi.org/10.1109/ICC.2010.5501894), [Egger 2014](https://theses.eurasip.org/document/qoe-analysis-for-interactive-internet-applications-in-the-presence-of-delay/), [ITU-T G.1030](https://www.itu.int/rec/T-REC-G.1030)) | Rated web quality ≈ a − b·ln(wait). The ITU web-browsing model is logarithmic. The rival IQX model is exponential. |
| [Nah 2004](https://doi.org/10.1080/01449290410001669914), [Galletta et al. 2004](https://aisel.aisnet.org/jais/vol5/iss1/1) | About 2 s is tolerable for web information retrieval. With N = 196 and delays of 0-12 s, losses level off past 4-8 s, and complex tasks tolerate longer waits. |
| [Tan et al., CHI 2026](https://arxiv.org/abs/2604.06183) | N = 240, TTFT of 2, 9 or 20 s, then streaming. Behaviour was "robust to latency". 2 s answers were rated less thoughtful (5.76 vs 6.09-6.11). At 20 s, users more often blamed faults. Abandonment was not measured. |
| [Gnewuch et al. 2022](https://doi.org/10.1007/s12599-022-00755-x) | N = 202. Chatbot delays helped novice users and hurt experienced ones. |
| [Andes](https://arxiv.org/abs/2404.16283), [Brysbaert 2019](https://doi.org/10.1016/j.jml.2019.104047) | Streaming quality is judged against reading speed (4.8 tokens/s). Tokens faster than reading do not improve experience. Silent reading runs at 238 words per minute. |

**Verdict:**
- For *perceived waiting*, a ratio or log penalty beats a linear one.
- No study measures how people trade *correctness* against log wait, so that functional form is an extrapolation **[ours]**.
- Absolute limits (10 s, fault-blaming at 20 s) mean a pure ratio penalty is too lenient for long waits **[ours]**.

## 3. Ways to elicit or calibrate κ

| Method | How we would do it | Cost | Caveat |
|---|---|---|---|
| **Stated pairwise** | "A: 12 s, right 6 in 10; B: 31 s, right 7 in 10?" Bisect on Δq for each slowdown r ∈ {1.5, 2, 3, 5} at base waits of 5 s and 30 s; κ = Δq*/log2(r). A 5-trial adjusting task matches longer ones ([Koffarnus & Bickel 2014](https://scholars.uky.edu/en/publications/a-5-trial-adjusting-delay-discounting-task-accurate-discount-rate/)). | About 10 min per person | People value time over twice as much in real choices as in hypothetical ones ([Brownstone & Small 2005](https://econpapers.repec.org/RePEc:eee:transa:v:39:y:2005:i:4:p:279-293)), so treat κ as a lower bound **[ours]**. This also tests the log form. |
| **Conjoint** | 15-20 choices per person over wait, chance of being right, task type and streaming; fit a conditional logit ([Louviere et al. 2000](https://doi.org/10.1017/CBO9780511753831)). | 20-50 people | Worth it only if κ varies by task. |
| **Revealed preference from logs** | Stop, regenerate, rephrase, mode switches, thumbs. [WildFeedback](https://arxiv.org/abs/2408.15549) mined satisfaction signals from 148K real conversations. | Production traffic | Abandonment can be "good" ([Li et al. 2009](https://doi.org/10.1145/1571941.1571951)). Hard messages get the slow model, so randomise. |
| **Patience model** | Maximise q·S(t), where S(t) is the share still waiting. Fit S by Kaplan-Meier on cancel times ([Brown et al. 2005](https://doi.org/10.1198/016214504000001808)). | Cancel data | Exponential patience implies a per-second penalty; power-law patience implies a log penalty. **The patience data choose the form [ours].** |
| **Bandit** | Randomise κ per session among {0.07, 0.11, 0.16}, logging the assignment probabilities for offline evaluation ([Li et al. 2011](https://arxiv.org/abs/1003.5956)), then use Thompson sampling. | Traffic; slow | Benchmarks already give quality, so only κ needs learning **[ours]**. |
| **Budget, SLO or knee** | Binary-search κ so that the 90th percentile (p90) of t/t_f is at most 2, or the absolute p90 is at most 30 s ([DistServe](https://arxiv.org/abs/2401.09670) on SLO attainment). | Free | It keeps a promise but does not measure a preference. Kneedle ([kneed](https://pypi.org/project/kneed/)) normalises to the unit square, so the knee depends on axis scaling **[ours]**. |
| **Expected time to correct** | t/q, or time to 99% success ([Rønnow et al. 2014](https://arxiv.org/abs/1401.2910)). | Free | Minimising t/q implies κ ≈ 0.69·q, about 0.4 at q = 0.6: far too strict. It also assumes users spot wrong answers and that retries are independent **[ours]**. Use as a sanity metric. |
| **Judge proxy** | Grade answers ([Zheng et al. 2023](https://arxiv.org/abs/2306.05685): over 80% agreement with humans); ask "is the slower answer noticeably better?" | Compute | Gives quality, not the exchange rate. LLM stand-ins for respondents do not replicate human answers ([Bisbee et al. 2024](https://doi.org/10.1017/pan.2024.5)). |

## 4. Recommendation

**Ship now (in order):**

1. **Keep the log-ratio rule and set κ from the user, not the knee.** The default `per_doubling: 0.11` in `src/llm_router/build.py` turns down the demo case: a penalty of 0.16 against a gain of 0.10. At κ = 0.11, the gain needed to pick a slower model is:

   | Slowdown | 1.5x | 2x | 2.7x | 3x | 5x | 10x |
   |---|---|---|---|---|---|---|
   | Gain needed | 0.06 | 0.11 | 0.16 | 0.17 | 0.26 | 0.37 |

2. **Run the 10-minute bisection with the user and 3-5 others.** Take the median κ. If κ is flat across r, the log form holds. If κ is higher at the 30 s base than at the 5 s base, step 3 is needed.
3. **Add an absolute term, −κ_abs·max(0, log2(t/20 s)).** The anchors are Nielsen's 10 s limit, Tan's 20 s finding and MixLLM's τ = 30 s. Set κ_abs from the bisection **[ours]**.
4. **Price the wait the user sees.** The CLI streams, so use t = load + prefill + thinking + max(0, n_out/decode_tps − n_out/4.8) **[ours]**. Check whether the choices change.
5. **Make κ a user setting**, as AutoMix and LLM Bandit do, and keep the "+Δq for r× the wait" explanation.

**Run in production:**

6. **Log each turn:** predicted q and t per model, the choice, the real TTFT and total time, stops, regenerates, rephrases, mode switches, thumbs, and assignment probabilities.
7. **Randomise κ ∈ {0.07, 0.11, 0.16} per session.** Fit S(t) by Kaplan-Meier on cancels, compare the groups, then switch to Thompson sampling.
8. **Replace the rule with q·S(t)** if the patience data support it.
9. **Monitor p90 of t/t_f and the absolute p90.** Enforce any promise by binary search on κ.

**Measure to show it is right:**

- **Held-out stated pairs:** reproduce the demo refusal and at least 80% of the pairs **[ours: target]**.
- **Form test:** κ agrees within its confidence intervals across r and across base waits.
- **Scale-free:** about the same share of messages goes to each model on the demo and reference machines (the `usage` output of `timing.py`).
- **Benchmarks:** quality and p50/p90 wait against fast and accurate modes, with paired bootstrap confidence intervals.
- **Online:** cancels per second of wait, switches to fast against switches to accurate, regenerates and thumbs. κ is right when switches are rare in both directions **[ours]**.

## Summary

1. Routing papers set the trade-off by a budget, a swept curve, or a user-set λ. None elicits it from users.
2. Our knee λ comes from the model pool's curve, not from what users will accept.
3. Perceived wait is roughly logarithmic (Weber's law, WQL, G.1030), which supports a per-doubling penalty.
4. Absolute limits (10 s, 20 s) still matter, so add a term for waits past 20 s.
5. Ship κ = 0.11 now. The demo refusal requires κ > 0.07.
6. Run a 10-minute bisection to set κ and test the log form.
7. Price the perceived wait (load, prefill, thinking, generation slower than reading), not the total.
8. In production, log signals and assignment probabilities, randomise κ, and fit patience from cancels.
9. Use the judge for quality only; expected time to a correct answer and the knee are sanity checks.
10. Accept κ when it reproduces held-out judgments, stays flat across slowdowns, and keeps mode switches rare.
