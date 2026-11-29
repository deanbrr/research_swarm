# Director notebook

## Round 1 (first round, no digest, incumbent = baseline ed42f8a4f1e8)

Read: constitution, tools, role card, PROBLEM.md, CANDIDATE.md, verification-finance.md, the whole scout channel
(dump), the synthesist's M000083-M000087. No evaluator call (the director does not explore).

Budget was 6 groups / 6 seats, which is the one-seat-per-group layout: one blind stage, no exchange inside a
group. So every seat has to deliver a complete, healthy finalist on its own, and diversity comes from the lanes.

Lanes chosen (charters posted as M000088-M000093, files groups/<G>/charter-r1.md, data in charters-r1.json,
generator gen.py):

| group | lane | forecast |
|---|---|---|
| A | zero-fit composite, score-to-weight map, volatility units | 0.45 |
| B | walk-forward fitted forecast (terms, label horizon, units, memory); generic second-order ridge as control | 0.50 |
| C | LONG SHOT, conjecture M000086: sparse four-term law with the product f07 x f10 | 0.30 |
| D | trading rule on a frozen forecast: no-trade band against smoothing at equal turnover | 0.45 |
| E | f05 burst days as events on a slow core; netting of an ordinary-day tilt | 0.50 |
| F | integration: 2^4 factorial of the components on the board, inclusion rule fixed in advance | 0.60 |

Forecast event, same for all: a healthy finalist verified as beating the incumbent AND the lane's own claim
holding with paired t >= 2 on out-of-sample dev days.

Design decisions and why:

- A common anchor REF (z(f01) + 0.5 z(f03), unsmoothed) is the first evaluation of every seat, so paired
  differences are comparable across groups next round.
- Shared ground rules G1-G8 in every charter: paired evidence from series files, walk-forward estimation,
  health margin per 355-day slice (turnover 0.42 on dev, worst rolling window reported), first call at any t,
  evaluator normalisation and state, trial discipline, one selection look.
- Group B is not told about the product term: its 90-term ridge is the generic-learner control for
  prediction (2) of M000086.
- Group F overlaps C, D and E on purpose (the "thing itself" rung of the ladder); it is an independent, shallow
  replication of each component and the only test of whether the gains add.
- M000087 (f09 as a regime clock, p 0.04) is not chartered: the synthesist's own weighing puts it inside the
  multiple-comparison band, and its pay-off on dev is small by its own account. Reconsider if a held-out result
  shows f03 failing.
- No research requests: the workflow takes them from round 2 on. Candidates for round 2, all listed as NOT FOUND
  by the scouts' syntheses: (1) a measured net comparison of a no-trade band against smoothing on a daily
  proportional-cost long/short book; (2) band theory for coupled coordinates (zero-sum, capped gross) or a
  noisy target; (3) a printed band-width formula for the proportional-charge case.

Things to check when round 1 reports:

- Did every seat run REF, and do the REF evals agree (behaviour twins expected)?
- Which component claims reached paired t >= 2 out of sample, and did F's main effects agree with the
  specialist groups (C product, D band, E burst switch, A/F vol units)?
- Health: worst rolling-355-day turnover of each finalist; any finalist near 0.5 is a release risk.
- Forecast calibration: compare the six forecasts above with what was verified.
