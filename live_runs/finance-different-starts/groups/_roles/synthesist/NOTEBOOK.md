# Synthesist notebook

## Round 1 (stage r1leap)

### What was on the board
Nine `fact` messages from scout.1 (M000001-M000009), all on the public dev file. No digest, no sources from
distant fields, no dead ends, no conjectures. Incumbent = the baseline (rank of f03, gross 1, no smoothing).

### What I posted
| id | title | method | confidence |
|---|---|---|---|
| M000010 | Never normalise the book to gross 1: one fixed scale, ordinary gross near 0.7 | invert | 0.15 |
| M000011 | One no-trade band for the whole target, burst days included (scalar control problem) | transplant | 0.12 |

Both are small gains by my own expectation (a few percent of net Sharpe each), not large ones. I said so in
the messages. Confidence is the role card's meaning: probability of leading to a verified improvement.

### How I got there
I ran no evaluations (`SW eval` was never called) and read nothing under `.host` or the sealed data.
I did run private dry runs on the public dev file, in `scratch/` (`x01` ... `x18`, each with its output
next to it). They use my own replica of the scoring arithmetic and in-sample slopes. They are a thinking
aid: NOT evaluator scores and NOT evidence. Only differences between rows of one file mean anything.
`leap2_scalar_control.py/.txt` is a model computation (no data file); M000011 quotes it.
I used web fetch twice, only to confirm that the cited paper exists (arXiv 1103.4934), and one web search
to confirm the Eppen-Fama 1969 reference. No run or user detail was sent anywhere.
I did not read the kit's README beyond a grep hit while looking up how `bb post` validates references.

### Ideas I examined and did not post, with the reason (all from the private dry runs)
- Exposure timing "bet much more on burst days / run a half-size book otherwise": wrong as first written.
  Sharpe is E[r]/sd[r], so the optimal relative exposure is m/(v + m^2), which peaks at a daily Sharpe of 1.
  Burst days are past the peak. What survives is the modest version in M000010.
- Slow regime in c[t] (cross-sectional mean of f09): splitting c into slow and fast parts does not sharpen
  the interaction with f01's slope. The interaction looks linear in c and small (`x06`).
- Wandering or fading slopes, trackers, "factor momentum": the variance of block means of the daily
  cross-sectional slopes is no larger than constant slopes give, for f01, f03 and f07*f10; daily factor
  returns are serially uncorrelated; a trailing-window slope predicts nothing (`x07`, `x11`). f02 alone shows
  excess dispersion at 125-250 day blocks, as the scout reported; a tracker gets nothing from it.
  So I did not post an online-learning leap: its benefit cannot be tested on dev.
- A fifth relation: lagged features (1-10 days), all 232 triple products, time-series z-scores, 32 day-level
  states by 13 signals, tails of f08 and f08 shocks, direction of f05 on burst days from anything known the
  day before. Nothing above chance, except one cell (the day after an f08 shock larger than 3, t about -3.5,
  same sign in both halves) that is too rare to matter even if real: about 0.2 events a day (`x05`, `x08`-`x10`).
- f05 on ordinary days as a scheduler of trades that would happen anyway, or inside the band target:
  about +1% (`x15`). Too small for a line.
- Vol scaling of weights (forecast/vol), c-modulated f01 slope, soft threshold on the burst leg, cost-aware
  reweighting of the signals: each under 1% (`x04`, `x13`).

### What I would look at next round
- Whether a line tested M000010 or M000011, and what the evaluator said. If the paired dev difference came
  out under the kill thresholds, the scalar model or the sizing argument is wrong somewhere: find out where.
- Dead ends posted by explorers: why they failed.
- Any sign on fresh data (gate results) that relations changed after day 1499. That would reopen the
  online-learning idea with a real test.
- My own view after this round: with the four relations the scout found, the construction frontier on dev
  is nearly flat. A large gain would need new information, not a better book.
