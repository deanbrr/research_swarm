"""Finalist of seat I.9. Probability that a co-investment loses capital.

Logistic regression of loss on ten decision-time features, refitted at every call on the outcomes known
so far (no fit(), so it is scored walk-forward on every split). The research notes enter as Gaussian
priors on the slopes (log odds ratios); the estimate is the posterior mode.

Prior mean and sd by the kind of sample behind each note:
  large multivariate samples, at face value, sd 0.15-0.20: N01 response days, N09 no request,
      N03 sponsor quartile, N07 entry premium, N11 deal-to-fund hinge, N05 leverage in its own three sectors;
  tiny samples (64 and 48 deals), halved, sd 0.30: N02 syndicate breadth, N12 GP commitment;
  centred at or near zero: first-time sponsor (N04 comes from another population), leverage outside the N05 sectors;
  not used: N08 (survey), N10 (one-variable comparison; vanishes next to response days and breadth),
      N06 (add_ons is recorded after the decision).
"""

import numpy as np

# (feature, prior mean, prior sd) in log-odds per unit of the feature
PRIORS = (
    ("resp_log2", 0.4055, 0.15),
    ("resp_missing", -0.4308, 0.15),
    ("synd_log2", 0.4582, 0.3),
    ("quart_lin", 0.7885, 0.2),
    ("first_time", 0.0000, 0.3),
    ("lev_cyc", 0.4055, 0.15),
    ("lev_other", 0.1000, 0.2),
    ("prem_25", 0.3365, 0.15),
    ("dtf_hinge", 0.4700, 0.2),
    ("gp_log2", -0.3992, 0.3),
)
INTERCEPT_MEAN = -0.8   # about a 31% loss rate
INTERCEPT_SD = 1.0
CYCLICAL = (1, 4, 6)    # industrials, consumer discretionary, energy and materials (sample of note N05)
P_LO, P_HI = 0.02, 0.98


def _num(t, key, fill):
    v = np.asarray(t[key], dtype=float)
    return np.where(np.isfinite(v), v, fill)


def _design(t):
    n = np.asarray(t["deal_id"]).shape[0]
    cols = {}
    r = np.asarray(t["response_days"], dtype=float)
    asked = np.isfinite(r)
    cols["resp_log2"] = np.where(asked, np.clip(np.log2(np.clip(np.where(asked, r, 6.0), 0.5, None) / 6.0), -2.6, 3.0), 0.0)
    cols["resp_missing"] = (~asked).astype(float)
    cols["synd_log2"] = np.clip(np.log2(np.clip(_num(t, "syndicate_breadth", 3.0), 1.0, None) / 2.0), -1.0, 3.4)
    q = np.asarray(t["sponsor_prior_quartile"], dtype=float)
    has_q = np.isfinite(q)
    cols["quart_lin"] = np.where(has_q, (np.clip(np.where(has_q, q, 2.5), 1.0, 4.0) - 2.5) / 3.0, 0.0)
    cols["first_time"] = (~has_q).astype(float)
    lev = np.clip(_num(t, "leverage", 5.0) - 5.0, -3.5, 4.0)
    cyc = np.isin(np.asarray(t["sector"]), CYCLICAL)
    cols["lev_cyc"] = lev * cyc
    cols["lev_other"] = lev * (~cyc)
    ratio = _num(t, "entry_multiple", 11.0) / np.clip(_num(t, "sector_median_multiple", 11.0), 1e-6, None)
    cols["prem_25"] = np.clip((ratio - 1.0) / 0.25, -2.5, 4.0)
    cols["dtf_hinge"] = (np.clip(_num(t, "deal_to_fund_ratio", 0.06), 0.10, 0.20) - 0.10) / 0.05
    cols["gp_log2"] = np.clip(np.log2(np.clip(_num(t, "gp_commitment", 2.0), 0.05, None) / 2.0), -3.2, 2.4)
    cols["rollover_10"] = np.clip((_num(t, "management_rollover", 34.0) - 34.0) / 10.0, -3.4, 6.0)
    cols["days_halvings"] = np.clip(-np.log2(np.clip(_num(t, "days_to_decide", 15.0), 1.0, None) / 15.0), -2.8, 2.4)
    return np.column_stack([np.ones(n)] + [cols[name] for name, _, _ in PRIORS])


_MEAN = np.array([INTERCEPT_MEAN] + [m for _, m, _ in PRIORS], dtype=float)
_PREC = 1.0 / np.array([INTERCEPT_SD] + [s for _, _, s in PRIORS], dtype=float) ** 2


def _posterior_mode(X, y):
    b = _MEAN.copy()
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30.0, 30.0)))
        g = X.T @ (y - p) - _PREC * (b - _MEAN)
        H = (X * (p * (1.0 - p))[:, None]).T @ X + np.diag(_PREC)
        step = np.linalg.solve(H, g)
        size = float(np.max(np.abs(step)))
        if size > 1.0:
            step = step / size
        b = b + step
        if size < 1e-10:
            break
    return b


def _base_rate(history, n):
    loss = np.asarray(history["loss"], dtype=float)
    known = np.isfinite(loss)
    rate = float(loss[known].mean()) if known.any() else 0.31
    return np.full(n, min(max(rate, P_LO), P_HI))


def predict(history, current):
    n = np.asarray(current["deal_id"]).shape[0]
    try:
        loss = np.asarray(history["loss"], dtype=float)
        known = np.isfinite(loss)
        b = _posterior_mode(_design(history)[known], loss[known])
        p = 1.0 / (1.0 + np.exp(-np.clip(_design(current) @ b, -30.0, 30.0)))
        p = np.clip(np.asarray(p, dtype=float).reshape(n), P_LO, P_HI)
        if not np.all(np.isfinite(p)):
            raise FloatingPointError("probability not finite")
        return p
    except Exception:
        return _base_rate(history, n)
