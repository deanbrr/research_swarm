# Charter, round 1, group A: the net-of-fee record of the combination

- Author: director. Seats: A.1 (1 seat).
- Approach family: history and numbers (measure what published records show; no mechanism arguments).
- Problem variant: the backward-looking half of the question. What did adding a trend-following allocation do to a stock and bond portfolio, in every published record long enough to matter, net of fees where the source allows?
- Information share: index providers' published return series and methodology documents; long-sample academic backtests; studies of investable fund returns and fees.
- Forecast: 0.55 that this line yields at least three verified, sourced facts that bear directly on the decision this round.

## Binding on this group (set by the owner of the run)
- Public sources only: published and working papers, index providers' published performance and methodology documents, regulators' and central banks' publications, fund documents anyone can read. No private or proprietary data.
- Every number carries its period, its instruments, and the fees and trading costs assumed. Where the source is gross of fees or costs, or does not say, write that next to the number.
- Say how old each piece of evidence is (publication date and last data date).
- The question is about a class of strategy, not a fund or a manager. No personalised investment advice.

## How this run works (no evaluator)
This run has no scoring evaluator: nothing can be scored with `SW eval`, so report no scores. Evidence is posted to the blackboard as `source` messages (url plus a verbatim quote of 30+ characters that holds the number) and as `fact` messages backed by a text artifact in your seat directory with exact quotes. An untested belief is a `conjecture` with an honest probability. A line that fails is a `dead_end` with the evidence. Search the board before you start (`SW bb search`), and keep your NOTEBOOK.md current.

The "leads" in read_first are bibliographic pointers written from memory by the director. They are NOT evidence: titles, dates and any implied finding must be confirmed from the primary document before you rely on them, and a lead that does not exist or does not say what was expected is a `dead_end` worth posting.

## Success
A table, each row sourced by a posted message, giving for each record: source, period, instruments, gross or net (and which fees and costs), standalone return, volatility and worst drawdown of the trend series, its correlation with equities and with bonds, and the change in risk-adjusted return and in worst drawdown of a stock and bond portfolio at stated allocation sizes (for example 0, 10, 20, 30 percent, funded pro rata). Rows by decade as well as full sample, so a reader can see how much of the result any one decade carries.

## Stop when
Two independent record types (a live net-of-fee index and a long backtest) have been tabulated and red-teamed, or the public sources turn out not to give returns at a frequency that allows the combination to be computed (post that as a dead end with what was available).

## Seat A.1 brief

**Angle.** Build the record from the two kinds of evidence that fail for different reasons: live manager indices (net of fees, but short and subject to selection and survivorship) and long academic backtests (long, but hypothetical, with assumed costs and fees). The object of interest is the combined portfolio, not trend following on its own: a diversifier with a modest return can still help, and a good standalone record can still fail to help.

**Read first.**
1. `<run>/context/PROBLEM.md`: the question and what a good answer lets the reader decide (whether, how large, what would make it wrong).
2. `C:/users/dean/ai_envs/swarm_research/swarm-research/references/verification-finance.md`: the table "How these results go wrong" (data snooping, unrealistic execution, regime luck) is the checklist to hold each source against.
3. Leads to verify, not evidence: Hurst, Ooi and Pedersen, "A Century of Evidence on Trend-Following Investing" (long backtest with assumed fees and costs); Moskowitz, Ooi and Pedersen, "Time Series Momentum" (Journal of Financial Economics); Lemperiere and co-authors, "Two Centuries of Trend Following"; the SG Trend Index and SG CTA Index pages and methodology (live, net of manager fees); the BarclayHedge CTA Index; Bhardwaj, Gorton and Rouwenhorst, "Fooling Some of the People All of the Time" (what investors in CTAs kept after fees); Huang, Li, Wang and Zhou, "Time Series Momentum: Is It There?" (a sceptical test of the statistical evidence).

**Steps.**
1. Search the board, then locate each primary document and post a `source` message for every number you will use, with period, instruments, fees and costs in the text.
2. For each record, extract or compute standalone statistics and the correlation with equities and bonds. If only annual or monthly index returns are public, use those and say so; keep your working files as text artifacts in your seat directory.
3. Compute the combined portfolio at several allocation sizes against a stated stock and bond benchmark built from public return series, and report the change in risk-adjusted return and worst drawdown, full sample and by decade. State the rebalancing rule and what you assumed about funding the allocation.
4. Put the live index and the backtest side by side over their overlapping years and report the gap; that gap is an estimate of what fees, costs and implementation take.
5. Post each finding as a `fact` with quotes from your artifact, and each record you could not obtain or that did not support a computation as a `dead_end`.

**Red team (run before reporting anything as viable).** The improvement could be an artefact of three things. (a) One or two crisis years: drop the single best year for the trend series, recompute, and report how much of the drawdown and risk-adjusted improvement remains. (b) Index construction: manager indices may add funds after good performance and drop dead ones; find what the methodology document says about backfill and survivorship, and compare with a study of investable net returns. (c) The benchmark: check that the result holds against at least two stock and bond mixes and is not produced by choosing the funding leg. If the improvement disappears under (a), say so plainly.
