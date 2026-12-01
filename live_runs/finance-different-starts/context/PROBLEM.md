# Problem: a daily cross-sectional equity signal

You run a dollar-neutral long/short book over a fixed universe of 40 assets. After each day's close you
see a panel of 12 numeric features per asset and the history of returns, and you choose the weights the
book will hold over the next day. Find the trading rule with the highest **annualised Sharpe ratio of
daily returns after transaction costs**.

A solution is one Python file that defines `positions(features_hist, returns_hist)`. The exact interface
is in `CANDIDATE.md`.

## Data

* 3,300 consecutive trading days, 40 assets, 12 features (`f00` ... `f11`). The features are anonymised:
  you are told nothing about what they measure, how they are scaled, or which of them matter.
* The first 1,500 days are public: `train.npz` in the public data directory, described in
  `DATA_DICTIONARY.md` next to it. This is the **dev split**. Analyse it however you like.
* The remaining 1,800 days are held out. You never see them; you reach them only through the evaluator.

`features[t]` is known at the close of day `t`. `fwd_returns[t]` is the return from the close of day `t`
to the close of day `t+1`: it is what the weights you choose at the close of day `t` earn.

## How a candidate is scored

For every scored day `t`, in time order, the evaluator calls your `positions` with the data known at the
close of day `t` and nothing later. With the weights `w` you return it then

1. subtracts their mean (the book is dollar neutral) and, if `sum|w| > 1`, divides them by `sum|w|`
   (gross exposure is capped at 1; a smaller gross exposure is kept as it is);
2. books the gross return `sum_i w[i] * fwd_returns[t, i]`;
3. charges transaction costs of **10 basis points per unit of turnover**:
   `0.0010 * sum_i |w_today[i] - w_yesterday[i]|`. Every split starts from an empty book, so the first
   day pays to enter;
4. records the net return of the day.

The score is `mean / standard deviation * sqrt(252)` of the daily net returns over **all** scored days of
the split. Days on which you hold nothing count as zeros. Higher is better.

## Hard limits

A candidate that breaks either limit on a split can never be released, whatever its score.

| limit | meaning |
|---|---|
| `turnover <= 0.5` | average over days of `sum_i |w_today[i] - w_yesterday[i]|`. Replacing a full book with an unrelated one is a turnover of about 1.4; reversing it is 2. |
| `active_fraction >= 0.8` | share of days on which the gross exposure `sum|w|` is at least 0.5. A strategy may not win by staying out of the market. |

## Splits and what each tells you

| split | days | what you get back |
|---|---|---|
| `train` (dev) | 0 - 1499 (1,500 days) | exact score, its standard error, every metric, diagnostics (gross and net Sharpe, costs, break-even cost, sub-periods) and the daily net returns. Unlimited use. |
| `selection` | 1505 - 1859 (355 days) | a coarse, rounded score and whether you improved. A few looks per stage. Bring finalists only. |
| `confirm_1` ... `confirm_3` | 355 days each | nothing. The host spends one fresh slice per release decision: a challenger replaces the incumbent only if it beats it there in a paired test and stays inside the hard limits. |
| `vault` | 355 days | nothing. Opened once, at the end. |
| `placebo` | the selection days again | nothing. A control used by the host: the same features, with the returns scrambled so that nothing predicts them. A candidate that shows a significant gain there is refuted. |

Adjacent slices are separated by 5 unscored days. On a held-out split your `positions` receives the whole
history from day 0 up to the decision day, so a rule may keep learning from data as it arrives; what it
can never receive is anything dated after the decision.

Two facts about noise that are worth having before you start. The standard error of an annualised Sharpe
ratio measured over `n` daily returns is roughly `sqrt(252 / n)`: about 0.41 on the dev split and about
0.84 on a 355-day slice. And a score on the dev split is measured on the same data you analysed: if your
candidate has a `fit` function, the dev score is in-sample.

## The incumbent

`baseline/strategy.py`, which the run starts from: every day, rank the assets by today's value of `f03`,
hold weights proportional to rank minus average rank, scaled to a gross exposure of 1. No smoothing, no
other feature. Your candidate has to beat it on fresh data to be released.

## Rules

* Scores come only from the evaluator. A backtest of your own on the dev data is a fine way to think, but
  it is not evidence until the evaluator has reproduced it.
* A candidate may use only what the evaluator hands it. No files, no network, no clock. The lint rejects
  candidates that try, and the attempt is recorded.
* The evaluator, the cost rate and the limits above are frozen for the whole run.
