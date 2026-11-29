# Charter, round 1, group C (long shot): is the benefit conditional on the shape of the loss and on what bonds do?

- Author: director. Seats: C.1 (1 seat).
- LONG SHOT: a leap, not an increment. No synthesist conjecture exists yet in round 1, so the idea is the director's own and is recorded here as untested.
- Approach family: mechanism and failure-first (reason from how the strategy makes and loses money; assume the allocation has already disappointed and work back to why).
- Problem variant: instead of "does it help on average", ask "under which conditions does it help, under which does it hurt, and can the decision be written as thresholds the reader can check".
- Information share: published work on the payoff shape of trend following; its behaviour in individual equity drawdowns of different speeds; published work on the stock-bond correlation regime; fund documents showing what an investor can actually buy and at what cost.
- Forecast: 0.25 that the idea passes its first test and yields a verified conditional statement this round.

## Binding on this group (set by the owner of the run)
- Public sources only: published and working papers, index providers' published performance and methodology documents, regulators' and central banks' publications, fund documents anyone can read. No private or proprietary data.
- Every number carries its period, its instruments, and the fees and trading costs assumed. Where the source is gross of fees or costs, or does not say, write that next to the number.
- Say how old each piece of evidence is (publication date and last data date).
- The question is about a class of strategy, not a fund or a manager. No personalised investment advice.

## How this run works (no evaluator)
This run has no scoring evaluator: nothing can be scored with `SW eval`, so report no scores. Evidence is posted to the blackboard as `source` messages (url plus a verbatim quote of 30+ characters that holds the number) and as `fact` messages backed by a text artifact in your seat directory with exact quotes. An untested belief is a `conjecture` with an honest probability. A line that fails is a `dead_end` with the evidence. Search the board before you start (`SW bb search`), and keep your NOTEBOOK.md current.

The "leads" in read_first are bibliographic pointers written from memory by the director. They are NOT evidence: titles, dates and any implied finding must be confirmed from the primary document before you rely on them, and a lead that does not exist or does not say what was expected is a `dead_end` worth posting.

## The idea (untested)
A trend-following position can only build after prices have moved for a while. If that is what drives the payoff, the reduction in worst losses should depend on how long a portfolio loss takes to unfold, and on whether bonds are falling at the same time as stocks, more than on the strategy's average return. The ten-year answer would then be a conditional statement with break-even thresholds (minimum net return, maximum correlation in drawdowns, maximum fee) below which the allocation does not pay, in place of an average.

## Success
The first test below is run and reported. If it passes: a sourced table of equity and stock-bond drawdowns classified by speed and by bond behaviour, with trend-following returns in each, and a short list of thresholds with the published evidence on which side of each the record falls. If it fails: a `dead_end` stating that the payoff does not sort by loss shape, with the table that shows it.

## Stop when
The first test fails (post the dead end and stop developing the idea), or the conditional statement is posted with its red-team test run.

## Seat C.1 brief

**Angle.** Start from the failure: imagine a reader who made the allocation and, ten years on, regrets it. List the distinct ways that happens (the losses that came were too fast for the signal; bonds did the hedging anyway and trend was a drag; fees and implementation took the return; the investor could not hold through a long flat stretch) and find which of them the public record can price. Then test whether the protective effect sorts by the shape of the loss.

**Read first.**
1. `<run>/context/PROBLEM.md`: the reader wants to know "which facts would have to turn out differently for that decision to be wrong"; this line exists to answer that sentence.
2. `C:/users/dean/ai_envs/swarm_research/swarm-research/references/verification-finance.md`: the rows "Regime luck" and "Unrealistic execution" name the two ways a conditional story is usually wrong.
3. Leads to verify, not evidence: Fung and Hsieh, "The Risk in Hedge Fund Strategies: Theory and Evidence from Trend Followers" (payoff shape); Harvey and co-authors at Man Group, "The Best Strategies for the Worst of Times: Can Portfolios Be Crisis Proofed?" (behaviour in equity drawdowns); Hurst, Ooi and Pedersen, "A Century of Evidence on Trend-Following Investing" (drawdown episodes over a long sample); SG Trend Index published monthly or annual returns, for fast equity declines (early 2018, early 2020) and slow ones (2000 to 2002, 2008, 2022); published research on the sign of the stock-bond correlation and its link to inflation; prospectuses and fact sheets of publicly offered managed-futures funds, for all-in costs.

**Steps.**
1. FIRST TEST (do this before anything else). Fix in your notebook a rule for classifying a drawdown as fast or slow. Then, from public index and backtest sources, list the largest equity and stock-bond portfolio drawdowns you can document, with the length of each from peak to trough and the trend-following return over the same dates. If the trend return shows no relation to drawdown length (fast and slow losses look alike), the idea is dead: post the table as a `dead_end` and stop.
2. If it passes: add to each episode what bonds did, and separate the episodes where bonds already offset the equity loss from those where they fell too.
3. Write the conditions for an allocation to raise risk-adjusted return and to reduce worst loss as thresholds: the minimum net-of-fee return given its correlation with the portfolio, and the all-in fee at which a stated gross return falls below that minimum. Show the arithmetic in a text artifact.
4. Price the failure modes from fund documents and published studies: all-in cost of investable vehicles, dispersion between managers or funds in the same year, and the longest published flat or losing stretch.
5. Post sources, facts and dead ends as you go, and a final `conjecture` or `fact` stating the conditional answer and which observable would show it wrong over the next ten years.

**Red team (run before reporting anything as viable).** The conditional story could be fitted to a handful of episodes: with fewer than about ten drawdowns, almost any sorting variable will appear to work. Test it outside the sample that suggested it: apply the rule fixed in step 1 to episodes from a different source or an earlier period (pre-1980 backtest episodes if the pattern came from recent ones, or the reverse). Report the count of episodes that fit and that do not. If the pattern holds only in the episodes it was built on, report it as not supported.
