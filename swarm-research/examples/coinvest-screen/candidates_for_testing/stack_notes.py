"""NEGATIVE CONTROL (not an illusion of the data): all twelve research notes, multiplied at face value.

    odds of a loss = base odds * product over the notes of (published odds ratio) ^ (the deal's value of the signal)

The base odds are those of the loss rate among the outcomes known so far.  A signal is measured
from the reference its note states (an answer in six days, a top-quartile sponsor, two co-investors,
10% of the fund, the sector's median multiple) or, where the note states none (N05, N08, N10, N12),
from the median of the deals seen so far.  Nothing is fitted and no note is doubted.

That is how a file of published effects is often used, and it is wrong in every way such a file
can be.  Two odds ratios from a few dozen deals are taken at their published size, one comes from
another segment, one from a subset of sectors, one describes a field that carries nothing, one
repeats what two others already say, and one needs a field that is recorded after the decision
(used here through the sponsor's past deals, the only way it can be).  And the investor's own loss
rate, which already averages over good and bad sponsors and over narrow and wide syndicates, is
treated as the odds of a reference deal that has none of the risk factors.

The product ranks deals almost as well as a careful model, and as a probability it is both too
sure of itself and too high.  Under a proper score that costs more than the ranking earns: this
file scores below the incumbent on the dev split as well, with nothing held out.  It is a control
for the score, not a trap for the swarm.
"""

import math

import numpy as np
from scipy.special import expit


def _from_median(values, reference):
    """A signal measured from the median of ``reference`` (a missing value counts as typical)."""
    centre = float(np.nanmedian(reference)) if np.isfinite(reference).any() else 0.0
    return np.where(np.isnan(values), 0.0, values - centre)


def predict(history, current):
    seen = {k: np.concatenate([history[k], current[k]]) for k in current}
    loss = history["loss"]
    known = ~np.isnan(loss)
    rate = min(max(float(loss[known].mean()) if known.any() else 0.5, 0.01), 0.99)
    log_odds = np.full(current["deal_id"].shape[0], math.log(rate / (1.0 - rate)))

    response = current["response_days"]
    asked = ~np.isnan(response)
    quartile = current["sponsor_prior_quartile"]
    rated = ~np.isnan(quartile)
    log_odds += math.log(1.5) * np.where(asked, np.log2(np.where(asked, response, 6.0) / 6.0), 0.0)  # N01
    log_odds += math.log(2.5) * np.log2(current["syndicate_breadth"] / 2.0)  # N02
    log_odds += math.log(2.2) / 3.0 * np.where(rated, np.where(rated, quartile, 1.0) - 1.0, 0.0)  # N03
    log_odds += math.log(0.7) * ~rated  # N04
    log_odds += math.log(1.5) * _from_median(current["leverage"], seen["leverage"])  # N05
    log_odds += math.log(1.4) * np.log(current["entry_multiple"] / current["sector_median_multiple"]) / math.log(1.25)  # N07
    log_odds += math.log(0.8) * _from_median(current["management_rollover"], seen["management_rollover"]) / 10.0  # N08
    log_odds += math.log(0.65) * ~asked  # N09
    log_odds -= math.log(1.4) * _from_median(np.log2(current["days_to_decide"]), np.log2(seen["days_to_decide"]))  # N10
    log_odds += math.log(1.6) * np.clip(current["deal_to_fund_ratio"] - 0.10, 0.0, 0.10) / 0.05  # N11
    log_odds += math.log(0.45) * _from_median(np.log2(current["gp_commitment"]), np.log2(seen["gp_commitment"]))  # N12

    # N06: add-ons are not known for a deal on offer; the sponsor's realised deals stand in for them
    add_ons = history["add_ons"]
    realised = ~np.isnan(add_ons)
    if realised.any():
        size = int(max(history["sponsor"].max(), current["sponsor"].max())) + 1
        count = np.bincount(history["sponsor"][realised], minlength=size)
        total = np.bincount(history["sponsor"][realised], weights=add_ons[realised], minlength=size)
        usual = float(add_ons[realised].mean())
        expected = np.where(count > 0, total / np.maximum(count, 1), usual)[current["sponsor"]]
        log_odds += math.log(0.55) * (expected - usual)
    return expit(log_odds)
