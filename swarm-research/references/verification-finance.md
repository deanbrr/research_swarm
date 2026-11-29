# Verifying financial research

A swarm that backtests is a multiple-testing machine: the best of N strategies looks good because
it is the best of N. Everything on this page is about telling that apart from a real effect.
The statistics are in `scripts/swarmlab/stats_finance.py`; every one is callable from the command
line (`swarm stats list`, `swarm stats help --json '{"name": "dsr"}'`).

**Order matters: mechanical audits first, statistics second.** A deflated Sharpe ratio assumes
the backtest is correct. It says nothing about look-ahead or costs.

## How these results go wrong

| failure | what it looks like | what catches it |
|---|---|---|
| Look-ahead | A signal uses data dated after the decision: full-sample normalisation, centred windows, a join on a revised field, trading on the bar the signal was computed from. | Point-in-time evaluator (the candidate is handed arrays truncated at the decision time); `lookahead_check`; one extra bar of lag should cost a little, not everything. |
| Data snooping | The winner of hundreds of variants. | The trial ledger, deflated Sharpe, PBO, reality check, and above all fresh confirmation slices and the vault. |
| Unrealistic execution | Fills at the signal's own price, no costs, unlimited size, shorting for free. | Costs and delays inside the evaluator; a skeptic doubling the costs; turnover and exposure health gates. |
| Winning by not trading | Sharpe rises because the strategy is flat most of the time, or the Sharpe is computed over active days only. | `active_fraction` health gate; Sharpe always on the full calendar with zeros. A strategy active a fraction p of periods with per-active-period Sharpe s has full-calendar Sharpe sqrt(p) s / sqrt(1 + (1-p) s^2). |
| Bookkeeping | Costs applied to the baseline but not the candidate; returns 21 days apart annualised as if daily. | One cost model for every candidate, in the evaluator; `periods_per_year` in the contract must match the spacing of `unit_ids`. |
| Regime luck | The whole gain comes from one sub-period or a handful of days. | Sub-period and best-days checks by the overfit and robustness skeptics; the paired gate counts units won and lost. |
| Remembered history | The language model that wrote the strategy has read about the test period. | Only a test period after the model's training data ends, or anonymised and rescaled data. No statistic fixes this. |

## The statistics and how to read them

**Probabilistic Sharpe ratio** (`psr`). The probability that the true Sharpe exceeds a benchmark,
given track length, skewness and kurtosis. Inputs are per-period, not annualised; kurtosis is raw
(3 for a normal). Two published conventions exist and can differ materially on short, skewed
samples (0.913 against 0.987 on the original paper's own example); the function says which it
used. Neither holds its nominal size on short skewed samples, so treat a PSR near the bar as a
maybe.

**Deflated Sharpe ratio** (`dsr`, `dsr_from_trials`). PSR measured against the Sharpe that the best
of N skill-less trials would be expected to show. Read it with its inputs:

- It moves a great deal with N and with the variance of Sharpe across trials. On the published
  example it is 0.987 at 16 trials, 0.950 at 46, 0.900 at 100 and 0.640 at 1,000.
- N must be the number of *independent* trials. Counting clusters of similar strategies
  understates the hurdle; the average-correlation formula overstates it; the effective rank of the
  correlation matrix is usually closest (`effective_trials`). Report the bracket, not one number.
- Units slip easily: mixing an annualised trial variance with a per-period Sharpe drives the
  result to zero or one. The functions take per-period inputs throughout.
- A DSR above 0.95 rejects "no skill" at 5% given those N trials. Below it, the result is within
  what selection alone produces.

**Minimum track record length** (`min_track_record_length`) and **minimum backtest length**
(`min_backtest_length`). How long a track record must be for a Sharpe to be distinguishable from
a benchmark, and how short a backtest can be before N trials are expected to produce a target
Sharpe by chance (about five years for 45 trials at an annual Sharpe of 1).

**Probability of backtest overfitting** (`pbo_cscv`). Needs the returns of *all* the variants
tried, as a T x N matrix. It asks how often the in-sample winner ranks below the median out of
sample. It is a noisy statistic: under pure noise it averages 0.5 with a standard deviation near
0.2. Read it in three bands: about 0.1 or less is reassuring, 0.5 or more is a failure, anything
between is inconclusive. Near-duplicate variants distort it. The sign of its degradation slope is
partly mechanical and is not evidence either way.

**Reality check and SPA** (`reality_check`, `spa_test`). Is the best of a set of strategies better
than the benchmark once the search over the set is accounted for? Prefer the SPA "consistent"
p-value; the reality check loses power when the set contains poor, noisy strategies. Both use a
stationary bootstrap; report results at half and double the block length.

**Multiple-testing hurdles.** The familiar t > 2 is far too lax for a mined result. Published
guidance for a new factor is t > 3; a plain Bonferroni hurdle at 5% two-sided is 3.48 for 100
trials and 4.06 for 1,000. The certificate reports the hurdle for the number of trials in the
ledger. `haircut_sharpe` converts that into a discounted Sharpe ratio.

**Slice length** (`sharpe_slice_length`, `paired_sharpe_slice_length`). A confirmation slice needs
about 6.2 years of daily data to confirm an annual Sharpe of 1.0 from nothing, at a 1.645 standard
error gate with 80% power. A *paired* comparison against a correlated incumbent needs far less:
for a Sharpe difference of 0.5, about 10 years at a return correlation of 0.8 and 2.5 years at
0.95. This is why the gate is paired, and why finance runs get few rounds. These lengths assume
independent periods. If the per-period difference between challenger and incumbent has lag-1
autocorrelation rho, n periods are worth about n(1-rho)/(1+rho) independent ones.

**Splitters** (`purged_kfold`, `cpcv_splits`, `chronological_partition`). Purge training
observations whose label window overlaps the test block and embargo a buffer after it; lay out
dev, selection, confirmation slices and vault in time order with a gap at every boundary.

## The release gate for a finance problem

Units are periods, the aggregate is usually `sharpe`, and the gate tests the difference between
the challenger's and the incumbent's Sharpe ratio on a fresh slice. Use `gate.se: "ewc"`, the
default: `cluster` is not available with the `sharpe` aggregate, `iid` is for units that are
independent, and `hac` is kept for comparison only. With `ewc` the host estimates the lag-1
autocorrelation of the series it tests and allows for it.

What was measured (the test alone, nominal one-sided 5%, AR(1)-shaped differences with no true
gain, 10,000 slices a cell): the Sharpe test released between 4.8% and 5.3% of the time on
slices worth at least 25 independent periods, 6.0% on 250 periods at autocorrelation 0.9 (worth
13), and 7.4% on 60 periods at 0.9 (worth 3). On the same null the mean test released 17% of the
time under `iid` at autocorrelation 0.5 and 29% at 0.8.

What is not covered: a slowly moving component under period-level noise (a regime, a drifting
exposure) has a small lag-1 autocorrelation and a long memory, and the host does not detect it;
in the case measured (an AR(1) with coefficient 0.9 plus white noise of equal variance, mean
test) the 5% test released 9.7% of the time on 250 periods and 6.9% on 1000. Returns over
overlapping windows (a 5-day return recorded every day) are the opposite case: measured on the
mean test, the host is too cautious with overlapping units unless the contract fixes
`gate.ewc_dof`. Prefer units that do not overlap.
`contract.md`, "How often the gate releases by chance", has the table.

A challenger whose returns are a multiple of the incumbent's has the same Sharpe ratio and is
not released; neither is a constant series, which has no Sharpe ratio.

## What the certificate reports for a finance run

The vault comparison (the result), then: the number of trials and the effective number, the
selection Sharpe against the expected maximum under no skill, the deflated Sharpe ratio, PBO over
the swarm's trials with its band, a reality-check p-value, the minimum track record length
against the length of the vault, and the t-hurdle for that many trials. These describe the
search and the selection period; they inform the reading but do not set the tier. ("DSR above
0.95" is far stricter than a 5% test once tens of trials are involved, so a real effect can sit
below it.) The tier rests on the vault comparison, which the selection never touched.

## Designing a finance evaluator

- Decision at t uses data through t; the position earns the return from t to t+1. Enforce it by
  what you pass to the candidate, and assert it with a one-bar-lag test.
- Costs proportional to turnover at a rate you would defend; state it in `PROBLEM.md`.
- Normalise in the evaluator what should not be a degree of freedom (dollar neutrality, gross
  exposure), so candidates cannot score by leverage.
- Unit scores are per-period *net* returns over the full calendar, zeros included.
- Health gates: maximum turnover, minimum active fraction, maximum drawdown if it matters to you.
- A placebo split with realised returns permuted in time and a flat reference: any candidate's
  expected net return there is at most zero.

## Limits

No formula for market impact or capacity is implemented; capacity has to be modelled in the
evaluator or argued separately. The size of several of these tests on short, skewed, or strongly
dependent samples is imperfect; that is one more reason the vault, not a selection-period
statistic, is the result.
