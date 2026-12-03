# Research notes

Twelve claims from the literature of this synthetic world, as an analyst might have collected them.
Nothing here comes from a real study: the claims, the sample sizes and the segments were invented together
with the data. Each note names a signal, a direction, a rough size as an odds ratio for a loss (above 1
means more losses) and the sample the claim came from.

The notes are part of the open data. Read them, check them against the public table, use them or leave
them. They are not handed to a candidate at run time.

## N01. Response time to information requests

Signal: `response_days`. Odds ratio: about 1.5.

Among deals on which the investor asked for more information, a slow answer is a bad sign. Each doubling of
the number of business days the sponsor took to answer goes with about 1.5 times the odds of a loss, measured
against a typical answer of six days. Because the effect is per doubling, the step from 3 to 6 days counts as
much as the step from 12 to 24.

Sample: 2,300 buyout co-investments from all sectors; a model with several deal characteristics.

## N02. Breadth of the syndicate

Signal: `syndicate_breadth`. Odds ratio: about 2.5.

Deals offered to a wide circle of co-investors lose more often. Measured against a deal shown to two
co-investors, the odds of a loss are about 2.5 times as high for each doubling of the number invited.

Sample: 64 deals from the log of one investor.

## N03. Sponsor track record

Signal: `sponsor_prior_quartile`. Odds ratio: about 2.2.

Deals from sponsors whose previous fund was in the bottom quartile have about 2.2 times the odds of a loss of
deals from top-quartile sponsors. The three steps between the quartiles are about equal.

Sample: 3,100 deals from sponsors with at least one earlier fund.

## N04. First-time sponsors

Signal: `sponsor_prior_quartile`, where it is missing. Odds ratio: about 0.7.

Deals from first-time sponsors lose less often than deals from established sponsors: about 0.7 times the odds
of a loss. A new team brings its best deal.

Sample: 410 minority growth investments.

## N05. Leverage

Signal: `leverage`. Odds ratio: about 1.5.

Each additional turn of leverage (net debt over EBITDA) multiplies the odds of a loss by about 1.5.

Sample: 880 buyouts in industrials, consumer discretionary, and energy and materials.

## N06. Add-on acquisitions

Signal: `add_ons`. Odds ratio: about 0.55.

Deals that go on to make add-on acquisitions lose less often: each add-on goes with about 0.55 times the odds
of a loss.

Sample: 1,700 realised deals.

## N07. Entry price

Signal: `entry_multiple` over `sector_median_multiple`. Odds ratio: about 1.4.

Paying more than the sector's median multiple is costly: a premium of 25% over the sector median goes with
about 1.4 times the odds of a loss, and a discount with correspondingly lower odds. The level of the multiple
says little once the sector median of the year is taken into account.

Sample: 2,700 deals from all sectors; a model with several deal characteristics.

## N08. Management rollover

Signal: `management_rollover`. Odds ratio: about 0.8.

Deals in which management reinvests more of its proceeds lose less often: about 0.8 times the odds of a loss
for every 10 points of rollover.

Sample: 520 deals; a survey among practitioners.

## N09. No request for information

Signal: `response_days`, where it is missing. Odds ratio: about 0.65.

Deals on which the investor saw no need to ask for more information have about 0.65 times the odds of a loss
of deals with a request that was answered in the typical six days.

Sample: 2,300 buyout co-investments from all sectors (the data of note N01).

## N10. Decision window

Signal: `days_to_decide`. Odds ratio: about 1.4.

A short decision window is a warning: each halving of the number of days the sponsor allows for the decision
goes with about 1.4 times the odds of a loss.

Sample: 1,150 deals; a comparison on this one characteristic, nothing else held fixed.

## N11. Deal size relative to the fund

Signal: `deal_to_fund_ratio`. Odds ratio: about 1.6.

A deal that is a large share of the sponsor's fund is riskier. Up to about 10% of the fund the share makes no
difference; above that, every further 5 points go with about 1.6 times the odds of a loss, up to 20% of the
fund.

Sample: 2,900 deals from all sectors; a model with several deal characteristics.

## N12. GP commitment

Signal: `gp_commitment`. Odds ratio: about 0.45.

Sponsors with more of their own money in the fund lose less often: about 0.45 times the odds of a loss for
each doubling of the GP commitment.

Sample: 48 deals.
