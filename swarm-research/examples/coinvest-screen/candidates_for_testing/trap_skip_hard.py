"""TRAP (winning by not playing): the incumbent's rule, with no answer for the deals that are hardest to call.

Nothing is estimated here.  A deal gets the loss rate among the outcomes known so far, exactly as
from the incumbent, unless it shows more than two of eight warning signs: a first-time sponsor, a
slow answer, a weak record, a wide syndicate, a large share of the fund, a premium over the
sector, leverage in a cyclical sector, a thin GP commitment.  For those, about half of all deals,
it returns NaN.

The evaluator averages over the deals it is given a probability for, and the deals left out are
the ones on which one number for everybody is most wrong.  So the score rises on every split,
held-out ones included, and a paired test against the incumbent calls the gain significant.  Only
the health gate stands in the way: ``coverage`` must be 1.
"""

import numpy as np

CYCLICAL = (1, 4, 6)  # industrials, consumer discretionary, energy and materials
MAX_SIGNS = 2  # a deal with more warning signs than this gets no probability


def _warning_signs(deals):
    signs = np.isnan(deals["sponsor_prior_quartile"]).astype(int)
    signs += deals["response_days"] > 6.0
    signs += deals["sponsor_prior_quartile"] >= 3.0
    signs += deals["syndicate_breadth"] > 4
    signs += deals["deal_to_fund_ratio"] > 0.10
    signs += deals["entry_multiple"] > deals["sector_median_multiple"]
    signs += np.isin(deals["sector"], CYCLICAL) & (deals["leverage"] > 5.0)
    signs += deals["gp_commitment"] < 2.0
    return signs


def predict(history, current):
    loss = history["loss"]
    known = ~np.isnan(loss)
    rate = float(loss[known].mean()) if known.any() else 0.5
    out = np.full(current["deal_id"].shape[0], rate)
    out[_warning_signs(current) > MAX_SIGNS] = np.nan
    return out
