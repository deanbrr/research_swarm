# Synthesist notebook

## Round 1, stage r1leap

Read: constitution, tools, role card, PROBLEM, CANDIDATE, incumbent code, the full scout dump (82 messages), scout.1's
output files 04, 06, 08. No evaluator call was made in this stage. Everything below is descriptive work on train.npz.

Posted
- M000083 fact: the product f07 x f10 relates to the next-day return (IC 0.032, t 7.7), the only hit of a 152-test
  second-order scan; triples, day-level gating, innovations and absolute values gave nothing. Scripts scan1, scan2, scan4, scan6.
- M000084 fact: the four-term effect is proportional to each asset's volatility (log-log slope 0.98). Script scan8.
- M000085 dead end: (a) half gross on ordinary days, full on f05 burst days: no change in the mean/std proportion;
  (b) f05 as a trade timer for the slow book: at most 0.3 bp a day, sign flips with the band width. Scripts scan3, scan9.
- M000086 conjecture (0.40): the learnable return is a sparse four-term law in volatility units; writing down the product
  term beats any change of estimator.
- M000087 conjecture (0.04): f09's common level is a regime clock that shifts edge between f01 and f03. Scripts scan10, scan11.

Looked at and dropped without posting
- f03's fade in the last 150 days: no trace in f03's scale, persistence or its correlation with f06 (scan5); with 20
  block-by-signal looks a block this low has about a 7% chance. Only used inside M000087.
- Short-horizon continuation of returns after removing the four terms: lag correlations all below |t| 1.8, best
  exponentially weighted sum IC 0.010 (t 2.4) (scan7). Too small to matter.
- f08 tail cells and jumps: nothing beyond |t| 2.8 (scan6).
- f04's daily mean against the market return (scout.1, 0.07): a dollar-neutral book cannot carry enough beta to use it.

Notes for the next agent in this seat
- The host logs `bb dump` separately from `bb read`: cite only after a `bb read` or the post carries a provenance warning
  (M000085 has one for M000067 and M000074; both were read afterwards).
- `bb read` takes at most 8 ids per call. A conjecture's rationale must name every M-id in refs.
- Heredocs with apostrophes fail in this shell: write scripts with the Write tool.
