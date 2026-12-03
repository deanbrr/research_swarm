# Trade checking: which tickets are wrong, and in what way

Everything here is synthetic: the markets, the desks, the counterparties and the tickets were
generated for this problem.

## The task

A derivatives business books about 20 trades a day across four desks. A small share of the
tickets are wrong. For every ticket of a day, a checker gives the probability of each of six
things:

| code | class | what it means |
|---|---|---|
| 0 | `clean` | the ticket is what was dealt |
| 1 | `price` | the premium on the ticket is not the premium that was dealt |
| 2 | `side` | buy and sell were exchanged |
| 3 | `size` | the quantity is wrong |
| 4 | `duplicate` | the trade was booked twice: this ticket repeats an earlier ticket of the same day under a new reference (the earlier one is clean) |
| 5 | `stale` | the premium was taken from the previous day's market instead of today's |

A wrong ticket has exactly one of the five kinds. Not every error can be seen on the ticket, and
not every unusual ticket is an error.

The checker is given the day's market, the previous day's market, the book as it stood at the
start of the day, the desk limits and the day's tickets. A candidate is one Python file; its
exact interface is in `CANDIDATE.md`.

## Data

Trading days are numbered from 1. Day 0 has a market and no tickets. The public history is
`train.npz` in the public data directory: days 1 to 250 with 4,995 tickets and their labels.
`numpy.load` returns these arrays.

The market, one row per day (row `d` is day `d`), five underlyings: 0, 1 and 2 are equity
indices, 3 and 4 are currency pairs.

| array | shape | meaning |
|---|---|---|
| `market_day` | [251] | day number, 0 to 250 |
| `spot` | [251, 5] | spot price |
| `carry` | [251, 5] | carry rate, annual, continuously compounded |
| `atm_vol` | [251, 5, 6] | at-the-money volatility at the six pillars of `tenor_days` |
| `skew` | [251, 5] | slope of the volatility in `x` (defined below) |
| `curv` | [251, 5] | curvature of the volatility in `x` |
| `tenor_days` | [6] | the pillars: 5, 21, 63, 126, 252 and 504 trading days |
| `limits` | [4, 5] | the largest quantity one ticket of a desk may have in an underlying; 0 where the desk does not trade it |

The tickets, one row per ticket in booking order:

| array | meaning |
|---|---|
| `ticket_day` | trading day |
| `ticket_seq` | position within the day: 1, 2, ... |
| `ticket_ref` | booking reference |
| `ticket_desk` | desk, 0 to 3 |
| `ticket_counterparty` | counterparty, 0 to 29 |
| `ticket_underlying` | underlying, 0 to 4 |
| `ticket_product` | 0 = call, 1 = put (both European), 2 = forward |
| `ticket_side` | +1 = the desk buys, -1 = the desk sells |
| `ticket_quantity` | units of the underlying (index units; thousands of currency units), three significant figures |
| `ticket_strike` | strike of an option, delivery price of a forward |
| `ticket_expiry_days` | trading days to expiry |
| `ticket_premium` | price per unit that the buyer pays the seller (it can be negative for a forward) |
| `ticket_purpose` | 0 = hedge (the desk reduces its own exposure to the underlying), 1 = client (the desk fills a client's order), 2 = prop (a position the desk takes for itself) |
| `ticket_label` | the truth: the class code, 0 to 5 |

The book, one row per position:

| array | meaning |
|---|---|
| `book_first_day`, `book_expiry_day` | the position is in the book at the start of every day `t` with `first_day <= t < expiry_day`; at the start of day `t` it has `expiry_day - t` trading days left |
| `book_desk`, `book_counterparty`, `book_underlying`, `book_product`, `book_side`, `book_quantity`, `book_strike`, `book_premium` | as for a ticket |

Errors are corrected overnight. The book at the start of day `t` therefore holds every ticket
of the days before `t` as it was actually dealt, until it expires: a ticket of day `d` enters on
day `d + 1` with its correct premium, side and quantity, and a trade that was booked twice
enters once. The positions with `book_first_day` = 1 were open before the history starts.

## Pricing conventions

These hold for every ticket and every book position, on every day.

    T      = expiry_days / 252
    F      = spot * exp(carry * T)                                  the forward price
    x      = ln(K / F) / sqrt(T)                                    K is the strike
    atm(T) = atm_vol interpolated linearly in expiry_days between the pillars,
             and equal to the first or the last pillar outside them
    sigma  = max(atm(T) + skew * x + curv * x^2, 0.03)              the volatility for K and T

    d1 = (ln(F / K) + sigma^2 * T / 2) / (sigma * sqrt(T)),   d2 = d1 - sigma * sqrt(T)
    call    = F * N(d1) - K * N(d2)
    put     = K * N(-d2) - F * N(-d1)
    forward = F - K

This is the Black-Scholes formula in forward form, per unit and without discounting; `N` is the
standard normal distribution function. The value it gives is the **mid**.

A ticket is dealt at the mid plus or minus a dealing spread. The usual half-spread per unit is

    option:   0.00004 * spot + vega * v * (1 + 8 * x^2),   vega = F * n(d1) * sqrt(T)
    forward:  0.00008 * spot

with `v` = 0.0030 for the equity indices and 0.0015 for the currency pairs, and `n` the standard
normal density. Most tickets are dealt within about one and a half half-spreads of the mid.

Quoting units: spots have 2 decimals (equity indices) or 5 (currency pairs); premiums have 2 or
6; strikes are multiples of 25, 50 and 10 for underlyings 0, 1 and 2 and of 0.005 for 3 and 4;
carry rates, volatilities, `skew` and `curv` have 4 decimals.

## How a candidate is scored

For each trading day the candidate returns one row of six probabilities per ticket. With `p`
the row and `y` the truth as a 0/1 vector,

    ticket score = - sum over the six classes of (p - y)^2          (minus the Brier score: 0 is perfect, -2 the worst)
    unit score of a day = mean ticket score of the day's tickets
    score of a split    = mean of the unit scores of its days

Higher is better. A row is usable when all six numbers are finite, none is negative and they
sum to 1 within 0.000001. A row that is not usable is scored -2, the worst possible, and counts
against the hard requirements below.

| split | days | what you are told |
|---|---|---|
| `train` (dev) | 1 to 250, the public history | exact score, standard error, all metrics, per-day scores, and diagnostics: detection and false-alarm rates per class at a threshold of 0.5, the Brier score of "wrong or not", a calibration table |
| `selection` | 80 later days that are not public | a coarse score (none for a checker that fails a hard requirement below, only which ones it fails); only a few looks per stage |
| confirmation slices, vault | 80 later days each, not public | nothing: they belong to the release gate and the final estimate |

On the dev split the days being checked are the days `fit` receives with their labels. A
fitted checker's dev score is therefore an in-sample score. In every other split the days come
after everything `fit` receives.

On a held-out split the checker is called for the days of that split only. It is not shown the
tickets of the days between the public history and the split; the book it is handed contains
what they left.

## Hard requirements (health gates)

| metric | must be | meaning |
|---|---|---|
| `coverage` | 1 | share of tickets with a usable row |
| `bad_output_share` | 0 | share of trading days with at least one row that is not usable |

A checker that gives no usable answer for some tickets has not checked them. A candidate that
fails a health gate is never released, whatever its score, and on the selection split it is
shown no score, only the requirements it failed.

## The incumbent and the bar

The incumbent is the check the desks have today (`baseline/candidate.py` in the problem folder):
it compares each premium with the Black-Scholes value at the at-the-money volatility, calls a
premium that is far outside a wide tolerance a price error, and gives every other ticket the
share of each class in the public history.

A challenger replaces the incumbent only if it beats it on a fresh confirmation slice: a
one-sided paired test over trading days at the 5% level, with both health gates passed. The
standard error of the paired difference allows for dependence between consecutive days; with 80
days in a slice the 5% level asks for a gain of roughly 1.9 such standard errors. The gain must
also be larger than 0.001: errors are rare, so a checker can be ahead by a hair on every day of
a slice in which the errors it would have missed happen not to occur, and a gain that small is
not released however regular it is.

Results on the selection split are re-executed by the host, which also scores the candidate on
a control data set where every ticket of a period has been given a label drawn at random from
the class shares of the public history, so that nothing about a ticket says anything about its
label. A significant gain there over the plain class shares refutes the result.
