"""Probability that a co-investment loses capital.

A logistic model of `loss`, refitted at every decision quarter on the outcomes known in `history`
(posterior mode under Gaussian priors). There is no fit(): the model learns from `history` alone,
so it is scored walk-forward on every split.

The priors carry the research notes, discounted by the quality of the sample behind each note:

  feature   definition                                              prior mean   sd    source
  lrd       log2(response_days / 6), 0 when no request was made       0.405     0.20   N01 at face value
  rd_miss   no request for information was made                      -0.431     0.20   N09 at face value
  lsb       log2(syndicate_breadth / 2)                               0.458     0.25   N02 halved (64 deals)
  spq       (prior quartile - 1) / 3, 0.5 for a first-time sponsor    0.788     0.25   N03 at face value
  first     first-time sponsor                                        0.0       0.25   N04 not trusted (other population)
  lev_a     (leverage - 5) in sectors 1, 4, 6                         0.405     0.20   N05 in the sectors of its sample
  lev_b     (leverage - 5) in the other sectors                       0.203     0.20   N05 halved outside its sample
  prem      log(entry multiple / sector median) / log(1.25)           0.336     0.15   N07 at face value
  lgp       log2(gp_commitment / 2)                                  -0.400     0.25   N12 halved (48 deals)
  sector    eight indicators                                          0.0       0.25   not in the notes

Left out: N06 (add_ons is recorded after the decision), N08 (survey), N10 (one-characteristic
comparison; nothing left once breadth and response time are in the model) and N11 (the hinge in
deal_to_fund_ratio earned nothing on the public table).

Features are centred on the mean over every deal seen so far (decision-time fields only), the
intercept prior is a loss rate of 0.30, and the probability is shrunk for the uncertainty of the
coefficients: p = sigmoid(eta / sqrt(1 + pi * var(eta) / 8)).
"""

import numpy as np

_LOG2 = np.log(2.0)
_PRIOR_MEAN = np.array([0.405, -0.431, 0.458, 0.788, 0.0, 0.405, 0.203, 0.336, -0.400])
_PRIOR_SD = np.array([0.20, 0.20, 0.25, 0.25, 0.25, 0.20, 0.20, 0.15, 0.25])
_SECTOR_SD = 0.25
_BASE_RATE = 0.30
_INTERCEPT_SD = 0.75
_N05_SECTORS = (1, 4, 6)  # industrials, consumer discretionary, energy and materials


def _num(table, key, fill):
    v = np.asarray(table[key], float)
    return np.where(np.isfinite(v), v, fill)


def _features(table):
    """Decision-time features, winsorised just outside the range of the public table."""
    n = np.asarray(table["deal_id"]).shape[0]
    rd = np.asarray(table["response_days"], float)
    no_request = ~np.isfinite(rd)
    lrd = np.log(np.maximum(np.where(no_request, 6.0, rd), 0.5) / 6.0) / _LOG2
    lrd = np.where(no_request, 0.0, np.clip(lrd, -3.0, 3.5))
    lsb = np.clip(np.log(np.maximum(_num(table, "syndicate_breadth", 2.0), 1.0) / 2.0) / _LOG2, -1.0, 4.0)
    q = np.asarray(table["sponsor_prior_quartile"], float)
    first = ~np.isfinite(q)
    spq = np.where(first, 0.5, np.clip((np.where(first, 2.5, q) - 1.0) / 3.0, 0.0, 1.0))
    sector = _num(table, "sector", -1.0).astype(int)
    in_n05 = np.isin(sector, _N05_SECTORS).astype(float)
    lev = np.clip(_num(table, "leverage", 5.0) - 5.0, -4.0, 4.5)
    entry = np.maximum(_num(table, "entry_multiple", 11.0), 1e-6)
    median = np.maximum(_num(table, "sector_median_multiple", 11.0), 1e-6)
    prem = np.clip(np.log(entry / median) / np.log(1.25), -3.5, 4.0)
    lgp = np.clip(np.log(np.maximum(_num(table, "gp_commitment", 2.0), 0.05) / 2.0) / _LOG2, -3.5, 3.0)
    X = np.column_stack([lrd, no_request.astype(float), lsb, spq, first.astype(float),
                         lev * in_n05, lev * (1.0 - in_n05), prem, lgp])
    S = np.zeros((n, 8))
    ok = (sector >= 0) & (sector < 8)
    S[np.arange(n)[ok], sector[ok]] = 1.0
    return X, S


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _posterior_mode(A, y, mean, sd):
    """Newton iterations; returns the mode and the inverse Hessian (the posterior covariance)."""
    precision = 1.0 / sd ** 2
    b = mean.copy()
    H = np.diag(precision)
    for _ in range(60):
        if A.shape[0]:
            p = _sigmoid(A @ b)
            g = A.T @ (p - y) + precision * (b - mean)
            H = (A * (p * (1.0 - p))[:, None]).T @ A + np.diag(precision)
        else:
            g = precision * (b - mean)
        step = np.linalg.solve(H, g)
        b = b - step
        if np.max(np.abs(step)) < 1e-9:
            break
    if A.shape[0]:
        p = _sigmoid(A @ b)
        H = (A * (p * (1.0 - p))[:, None]).T @ A + np.diag(precision)
    return b, np.linalg.inv(H)


def predict(history, current):
    n = np.asarray(current["deal_id"]).shape[0]
    Xh, Sh = _features(history)
    Xc, Sc = _features(current)
    centre = np.vstack([Xh, Xc]).mean(axis=0)
    Ah = np.column_stack([np.ones(Xh.shape[0]), Xh - centre, Sh])
    Ac = np.column_stack([np.ones(n), Xc - centre, Sc])
    mean = np.concatenate([[np.log(_BASE_RATE / (1.0 - _BASE_RATE))], _PRIOR_MEAN, np.zeros(8)])
    sd = np.concatenate([[_INTERCEPT_SD], _PRIOR_SD, np.full(8, _SECTOR_SD)])
    loss = np.asarray(history["loss"], float)
    known = np.isfinite(loss)
    b, cov = _posterior_mode(Ah[known], loss[known], mean, sd)
    eta = Ac @ b
    var = np.einsum("ij,jk,ik->i", Ac, cov, Ac)
    p = _sigmoid(eta / np.sqrt(1.0 + np.pi * var / 8.0))
    return np.clip(p, 0.02, 0.98)
