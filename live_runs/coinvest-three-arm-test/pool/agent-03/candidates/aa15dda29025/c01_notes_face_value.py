"""Control: the eleven usable research notes taken at face value (N06 needs a post-decision field).
Nothing is learned from outcomes except the intercept, which is set so that the mean fitted
probability over the known outcomes equals their loss rate."""

import numpy as np
from scipy import special


def _f(d, k):
    return np.asarray(d[k], dtype=float)


def _index(d):
    rd = _f(d, "response_days")
    rmiss = np.isnan(rd)
    eta = np.where(rmiss, -0.431, 0.405 * np.log2(np.maximum(np.where(rmiss, 6.0, rd), 0.5) / 6.0))   # N01, N09
    eta = eta + 0.916 * np.log2(np.maximum(_f(d, "syndicate_breadth"), 1.0) / 2.0)                     # N02
    q = _f(d, "sponsor_prior_quartile")
    qmiss = np.isnan(q)
    eta = eta + np.where(qmiss, 0.263 * 1.5 - 0.357, 0.263 * (np.where(qmiss, 1.0, q) - 1.0))           # N03, N04
    eta = eta + 0.405 * (_f(d, "leverage") - 5.0)                                                       # N05
    eta = eta + 1.508 * np.log(_f(d, "entry_multiple") / _f(d, "sector_median_multiple"))               # N07
    mr = _f(d, "management_rollover")
    eta = eta - 0.0223 * (np.where(np.isnan(mr), 35.0, mr) - 35.0)                                      # N08
    eta = eta - 0.336 * np.log2(np.maximum(_f(d, "days_to_decide"), 1.0) / 15.0)                        # N10
    eta = eta + 0.470 * np.clip((_f(d, "deal_to_fund_ratio") - 0.10) / 0.05, 0.0, 2.0)                  # N11
    eta = eta - 0.799 * np.log2(np.maximum(_f(d, "gp_commitment"), 0.05) / 2.0)                         # N12
    return np.nan_to_num(eta)


def predict(history, current):
    loss = _f(history, "loss")
    known = np.isfinite(loss)
    n = np.asarray(current["deal_id"]).shape[0]
    if not known.any():
        return np.full(n, 0.5)
    eta_h = _index(history)[known]
    y = loss[known]
    b0 = -0.85 - float(eta_h.mean())
    for _ in range(100):                     # Newton on the intercept alone, weak prior N(start, 1.5^2)
        pr = special.expit(b0 + eta_h)
        g = float(np.sum(pr - y)) + (b0 - (-0.85 - float(eta_h.mean()))) / 2.25
        h = float(np.sum(pr * (1.0 - pr))) + 1.0 / 2.25
        step = g / h
        b0 -= step
        if abs(step) < 1e-10:
            break
    return np.clip(special.expit(b0 + _index(current)), 0.01, 0.99)
