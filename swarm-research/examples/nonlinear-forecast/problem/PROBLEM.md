# Forecasting twelve weekly financial series, four weeks ahead

## The task

A desk follows twelve weekly financial series: spreads, volatility measures and rates, anonymised
and rescaled. Every fourth week it needs a forecast of each series for each of the next four
weeks, made with everything observed up to and including the week of the forecast. Three
market-wide driver series are observed along with them: a stress index, a liquidity index and a
policy index.

The series are persistent and noisy. Some respond to the drivers in ways a straight line does not
capture.

A candidate is one Python file that produces these forecasts. Its exact interface is in
`CANDIDATE.md`.

## Data

The data are synthetic: they were generated for this problem and describe no real market.

The public history is `train.npz` in the public data directory: 624 consecutive weeks.
`numpy.load` returns these arrays:

| array | shape | meaning |
|---|---|---|
| `week` | [624] | week index, 0 to 623 |
| `series` | [12, 624] | the twelve series. These are the targets. |
| `drivers` | [3, 624] | row 0 the stress index, row 1 the liquidity index, row 2 the policy index |

Row `s` of `series` is the same series in every file and in every call. Which of the twelve is a
spread, a volatility or a rate is not disclosed, and the units are arbitrary.

Nothing about a later week is known in an earlier one: there are no planned or scheduled values.
At a forecast origin the drivers, like the series, are known up to and including the origin week
and not beyond.

## How a candidate is scored

Forecast origins are four weeks apart. For each origin `t` and each series `s` the candidate
forecasts the series in weeks `t+1` to `t+4`. One forecast's error is its absolute error divided
by a scale for its series and horizon. The scale is the mean absolute error of the last-value
forecast (the value of the origin week) at that horizon, taken over every week of the 624 public
weeks, so a scaled error of 1 means "as wrong as the last value usually is that many weeks ahead".

    unit score of origin t  =  - mean over the 12 series and 4 horizons of the scaled absolute error
    score of a split        =  mean of the unit scores of its origins

This is a negative MASE. Higher is better, and the last-value forecast scores about -1. Absolute
error rewards the conditional median, not the mean.

The horizon is four weeks and the origins are four weeks apart, so the weeks scored for one origin
are never scored for another.

| split | origins | what you are told |
|---|---|---|
| `train` (dev) | 78: weeks 311, 315, ..., 619 of the public history | exact score, standard error, all metrics, error breakdowns, per-origin scores |
| `selection` | 78, in a later period that is not public | a coarse score (none for a candidate that fails a hard requirement below, only which one); only a few looks per stage |
| confirmation slices, vault | 78 each, in later periods that are not public | nothing: they belong to the release gate and the final estimate |

On the dev split the forecast origins lie inside the period that `fit` receives. A model can
therefore see, while it is being fitted, the very weeks it is later asked to forecast there, and
the dev score of a fitted model is an in-sample score. In every other split the origins come after
everything `fit` receives.

At every origin, in every split, the candidate is handed the whole history from week 0 up to and
including the origin week.

## Hard requirements (health gates)

| metric | must be | meaning |
|---|---|---|
| `coverage` | 1 | share of (origin, series) pairs with a usable forecast for all 4 weeks |
| `bad_forecast_share` | 0 | share of forecasts that are missing, not finite or beyond 1e6 in absolute value |

The score is averaged over the forecasts a candidate gives, so a candidate that leaves series out
is not comparable with one that forecasts everything. A candidate that fails a health gate is never
released, whatever its score.

## The incumbent and the bar

The incumbent (`baseline/candidate.py` in the problem folder) fits, for each series, a linear
autoregression of order 2 with the three drivers of the same week as further regressors:

    series[s, w+1] = c + p1 * series[s, w] + p2 * series[s, w-1] + b . drivers[:, w] + error

by least squares on the whole history at each origin, and iterates it to four weeks with the
drivers held at their last observed values.

A challenger replaces the incumbent only if it beats it on a fresh confirmation slice: a one-sided
paired test over the 78 forecast origins at the 5% level, with both health gates passed. The
standard error of the paired difference allows for dependence between neighbouring origins, and
with 78 origins the 5% level asks for a gain of about 1.9 such standard errors, more if the
differences are persistent.

Results on the selection split are re-executed by the host, which also scores the candidate on a
control data set where no forecaster can have skill. A significant gain there refutes the result.
