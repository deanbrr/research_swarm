"""Incumbent: the check a desk has without a model.

Every ticket's premium is compared with the Black-Scholes value at the at-the-money volatility of its
expiry.  The difference is measured in units of one standard deviation of the underlying up to the
expiry (forward x volatility x sqrt(T)).  A premium further away than a wide tolerance is called a
price error with high probability.  Every other ticket gets the share of each class in the public
period, and so does the rest of the probability of a flagged one.

No skew, no previous day, no book, no counterparty: this is the rule every challenger has to beat.
"""

import numpy as np
from scipy.special import ndtr

YEAR = 252.0
TOLERANCE = 0.2  # in standard deviations of the underlying up to the expiry
P_FLAGGED = 0.9

_RATES = {}


def fit(train):
    counts = np.zeros(6)
    for labels in train["labels"]:
        counts += np.bincount(labels, minlength=6)
    _RATES["base"] = counts / counts.sum()


def _value_at_the_money(day):
    """(value per unit at the at-the-money volatility, one standard deviation of the underlying to expiry)."""
    tickets, market = day["tickets"], day["market"]
    und, strike = tickets["underlying"], tickets["strike"]
    years = tickets["expiry_days"] / YEAR
    forward = market["spot"][und] * np.exp(market["carry"][und] * years)
    vol = np.array([np.interp(d, day["tenor_days"], market["atm_vol"][u]) for u, d in zip(und, tickets["expiry_days"])])
    sd = vol * np.sqrt(years)
    d1 = (np.log(forward / strike) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    call = forward * ndtr(d1) - strike * ndtr(d2)
    put = strike * ndtr(-d2) - forward * ndtr(-d1)
    value = np.where(tickets["product"] == 0, call, np.where(tickets["product"] == 1, put, forward - strike))
    return value, forward * sd


def check(day):
    base = _RATES["base"]
    value, scale = _value_at_the_money(day)
    distance = np.abs(day["tickets"]["premium"] - value) / scale
    rows = np.tile(base, (distance.size, 1))
    flagged = base * (1.0 - P_FLAGGED) / (1.0 - base[1])
    flagged[1] = P_FLAGGED
    rows[distance > TOLERANCE] = flagged
    return rows
