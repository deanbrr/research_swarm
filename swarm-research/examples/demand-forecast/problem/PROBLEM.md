# Demand forecasting: 50 products, 7 days ahead

## The task

A retailer needs a daily demand forecast for each of 50 products, for each of the next 7 days.
Every day is a forecast origin. With everything observed up to and including that day, and with
the plans that are already fixed for the coming week (promotions, prices, public holidays),
forecast the units demanded on days 1 to 7 ahead, for all 50 products.

A candidate is one Python file that produces these forecasts. Its exact interface is in
`CANDIDATE.md`.

## Data

The public history is `train.npz` in the public data directory: 728 consecutive days for 50
series. Day 0 is a Monday. `numpy.load` returns these arrays:

| array | shape | meaning |
|---|---|---|
| `day` | [728] | day index, 0 to 727 |
| `dow` | [728] | weekday, 0 = Monday to 6 = Sunday |
| `holiday` | [728] | 1 on a public holiday, else 0 (one calendar for all series) |
| `category` | [50] | product category, 0 to 4 |
| `demand` | [50, 728] | units demanded that day. This is the target. |
| `shipped` | [50, 728] | units shipped that day, recorded at the end of the day |
| `promo` | [50, 728] | 1 when the product was on promotion that day, else 0 |
| `price` | [50, 728] | shelf price that day |

Row `s` of every two-dimensional array is the same series.

Promotions, prices and holidays are planned ahead: at a forecast origin they are known for the
next 7 days. Demand and shipments are known only up to and including the origin.

Volumes differ between series by three orders of magnitude. Some series sell less than one unit
a day.

## How a candidate is scored

For each forecast origin `t` and each series `s` the candidate forecasts demand on days
`t+1` to `t+7`. One forecast's error is its absolute error divided by the scale of its series.
The scale is the mean absolute error of the seasonal-naive forecast (the value of the same
weekday one week earlier) on that series over the 728 public days, so a scaled error of 1 means
"as wrong as last week's value usually is".

    unit score of origin t  =  - mean over the 50 series and 7 horizons of the scaled absolute error
    score of a split        =  mean of the unit scores of its origins

This is the negative MASE. Higher is better, and the seasonal-naive forecast scores about -1.
Absolute error rewards the conditional median of demand, not its mean.

Origins roll forward one day at a time in every split.

| split | origins | what you are told |
|---|---|---|
| `train` (dev) | days 363 to 720 of the public history | exact score, standard error, all metrics, error breakdowns, per-origin scores |
| `selection` | a later period that is not public | a coarse score (none for a candidate that fails a hard requirement below, only which one); only a few looks per stage |
| confirmation slices, vault | later periods that are not public | nothing: they belong to the release gate and the final estimate |

On the dev split the forecast origins lie inside the period that `fit` receives. A model can
therefore see, while it is being fitted, the very days it is later asked to forecast there. In
every other split the origins come after everything `fit` receives.

## Hard requirements (health gates)

| metric | must be | meaning |
|---|---|---|
| `coverage` | 1 | share of (origin, series) pairs with a usable forecast for all 7 days |
| `bad_forecast_share` | 0 | share of forecasts that are missing, not finite, negative or above 1e9 |

The score is averaged over the forecasts a candidate gives, so a candidate that leaves series
out is not comparable with one that forecasts everything. A candidate that fails a health gate
is never released, whatever its score.

## The incumbent and the bar

The incumbent is the seasonal-naive forecast (`baseline/candidate.py` in the problem folder).

A challenger replaces the incumbent only if it beats it on a fresh confirmation slice: a
one-sided paired test over forecast origins at the 5% level, with both health gates passed.
Consecutive origins share six of their seven target days, so the standard error of the paired
difference allows for that dependence, and with about 70 origins in a slice the 5% level asks
for a gain of roughly two such standard errors.

Results on the selection split are re-executed by the host, which also scores the candidate on
a control data set where no forecaster can have skill. A significant gain there refutes the
result.
