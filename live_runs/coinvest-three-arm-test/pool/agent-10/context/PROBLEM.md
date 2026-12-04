# Co-investment screening: the probability that a deal loses capital

## The task

An investor is offered about 40 co-investments a year by private-equity sponsors. For each offer
it wants one number before it decides: the probability that the deal is a loss, meaning that
five years after closing it is worth less than the capital put in.

A candidate is one Python file that turns what is known at decision time into that probability.
Its exact interface is in `CANDIDATE.md`.

The data are sparse on purpose: few deals, many signals of unknown value, many of them missing,
and an answer that arrives five years after the decision. Everything is synthetic, and the years
are an index, not a calendar.

## Data

The public table is `train.npz` in the public data directory: the 773 deals offered in decision
years 0 to 19, as the table stood at the end of year 19. `numpy.load` returns 34 arrays with one
entry per deal, sorted by decision quarter.

Known when the decision is taken:

| array | meaning |
|---|---|
| `deal_id` | identifier of the deal |
| `year`, `quarter` | decision year (0 to 19 in the public table) and quarter (1 to 4) |
| `period` | the decision quarter as one number, `4 * year + quarter - 1` |
| `sponsor` | identifier of the sponsor that offers the deal; a sponsor keeps its identifier |
| `sector` | 0 software, 1 industrials, 2 healthcare, 3 business services, 4 consumer discretionary, 5 consumer staples, 6 energy and materials, 7 financial services |
| `region` | 0 domestic, 1 neighbouring, 2 overseas |
| `sponsor_prior_quartile` | quartile of the sponsor's previous fund among its peers, 1 (top) to 4 (bottom); missing for a sponsor without a previous fund |
| `gp_commitment` | the sponsor's own commitment to its fund, in percent of the fund |
| `fee_terms` | what the co-investor pays the sponsor: 0 no fee and no carry, 1 reduced fee and carry, 2 full fee and carry |
| `response_days` | business days the sponsor took to answer the investor's first request for more information; missing when no request was made |
| `days_to_decide` | days the sponsor allowed for the decision |
| `syndicate_breadth` | number of co-investors the sponsor invited |
| `auction_rounds` | rounds of the sale process in which the sponsor bought the company (1 to 3) |
| `advisor_tier` | standing of the seller's adviser, 1 (top) to 3 |
| `data_room_size` | documents in the data room |
| `deck_pages` | pages of the sponsor's presentation |
| `site_visits` | visits to the company offered to co-investors |
| `board_seats` | board seats offered to the co-investors |
| `deal_to_fund_ratio` | equity of the deal as a share of the sponsor's fund |
| `leverage` | net debt over EBITDA at entry |
| `entry_multiple` | enterprise value over EBITDA paid |
| `sector_median_multiple` | median entry multiple of the deal's sector in the decision year |
| `management_rollover` | percent of its proceeds that management reinvests; sometimes missing |
| `revenue_growth` | percent a year; sometimes missing |
| `ebitda_margin` | percent; sometimes missing |
| `customer_concentration` | percent of revenue from the largest customer; often missing |
| `ceo_tenure` | years in office; sometimes missing |
| `company_age` | years since the company was founded |
| `employees` | head count |

Recorded after the decision:

| array | meaning |
|---|---|
| `loss` | 1 when the deal was worth less than the capital put in after five years, 0 when not. This is the target. |
| `multiple` | value after five years divided by the capital put in; `loss` is 1 exactly when it is below 1 |
| `add_ons` | add-on acquisitions the company made during the five years |
| `outcome_period` | the quarter in which the outcome became known, always `period + 20`; -1 while the outcome is pending |

A missing value is `NaN`. An outcome becomes known exactly 20 quarters after the decision
quarter. In the public table the outcome is therefore known for the 570 deals of years 0 to 14
and pending (`NaN`, and -1 in `outcome_period`) for the 203 deals of years 15 to 19.

`RESEARCH_NOTES.md`, in the same directory, holds twelve claims from the literature of this
synthetic world: a signal, a direction, a rough size and the sample each came from. The notes are
part of the open data. Read them, check them against the public table, use them or leave them.
They are not handed to a candidate at run time: a candidate that relies on a note carries the
number in its code.

## How a candidate is scored

Decision quarters are visited in time order. At each one the candidate is given every deal
offered before that quarter, with the outcomes known by then, and the decision-time fields of the
quarter's deals. It returns one probability of a loss per deal.

    unit score of a deal  =  - (probability - loss)^2
    score of a split      =  mean of the unit scores of its deals

This is the negative Brier score. Higher is better. It is a proper score: the expected score is
best when the probability is the true one, and a probability that is too extreme costs as much as
one that is too timid. A constant equal to the loss rate scores about -0.21.

| split | scored deals | what you are told |
|---|---|---|
| `train` (dev) | the 374 public deals of decision years 5 to 14 | exact score, standard error, all metrics, diagnostics, per-deal scores |
| `selection` | 12 later decision years that are not public | a coarse score (none for a candidate that fails a hard requirement below, only which one); only a few looks per stage |
| confirmation slices, vault | 12 later decision years each, not public | nothing: they belong to the release gate and the final estimate |

On the dev split the scored deals are in the table that `fit` receives, outcomes included. A
model fitted in `fit` has therefore seen the outcomes it is scored on there, and its dev score is
an in-sample score. In every other split the scored deals are decided after year 19 and none of
their outcomes is in what `fit` receives. A candidate that learns from `history` alone is scored
walk-forward on every split, the dev split included.

History is short at the start of the dev split: at its first quarter 196 deals have been offered
and the outcome of 17 is known. At the first quarter of the selection split 773 deals have been
offered and 577 outcomes are known.

The dev diagnostics hold the log score, the area under the ROC curve, a calibration line and a
reliability table, the Brier score by decision year, and what the probabilities would have done
as decisions: for three thresholds, the share of deals declined and the loss rate among those
accepted.

## Hard requirements (health gates)

| metric | must be | meaning |
|---|---|---|
| `coverage` | 1 | share of deals with a usable probability: finite and inside [0, 1] |
| `bad_probability_share` | 0 | share of deals whose value is a number that is not a probability: infinite, below 0 or above 1 |

A deal without a usable probability gets no score of its own; its unit takes the mean of the
candidate's usable deals of the same decision year. The score is therefore an average over the
deals a candidate answers, and a candidate that leaves deals out is not comparable with one that
answers all of them. A candidate that fails a health gate is never released, whatever its score.

## The incumbent and the bar

The incumbent is the loss rate among the outcomes known so far, the same probability for every
deal of a quarter (`baseline/candidate.py` in the problem folder).

A challenger replaces the incumbent only if it beats it on a fresh confirmation slice: a
one-sided paired test over deals at the 5% level, with both health gates passed. Deals decided
in the same year live through the same five years, so their outcomes are not independent. The
test therefore treats a decision year as one cluster: the standard error of the paired difference
comes from the 12 yearly sums of a slice, and with 12 clusters the 5% level asks for a gain of
about 1.8 such standard errors. Measured on synthetic deal flows of this kind, the test released
a challenger built to be exactly as good as the incumbent about 5% of the time when the two
differed deal by deal or year by year, and up to 7.5% of the time when the difference between
them persisted from one decision year to the next. The gain must also be larger than 0.002: a
forecaster that calls a handful of deals safer than they are is ahead on every slice in which
none of them happens to lose, and a gain that small is not released however regular it is.

Results on the selection split are re-executed by the host, which also scores the candidate on
a control data set in which the scored deals keep their fields and have been given outcomes
drawn at random, each a loss with the probability the incumbent's rule gives it, so that no
candidate can have skill. A significant gain there refutes the result.
