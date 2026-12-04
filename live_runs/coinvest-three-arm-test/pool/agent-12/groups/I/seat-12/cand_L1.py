"""MAP logistic model of loss, learned walk-forward from history, with Gaussian priors centred on
discounted research notes. No fit(): everything comes from `history`, so every split is walk-forward.

Features (decision-time only) and prior mean / sd of the log-odds coefficient:
  lrd      log2(response_days / 6), 0 when no request        N01 0.405            sd 0.20
  rd_miss  no request made                                    N09 log(0.65)        sd 0.20
  lsb      log2(syndicate_breadth / 2)                        N02 halved (n=64)    sd 0.25
  spq      (prior quartile - 1) / 3, 0.5 when missing         N03 log(2.2)         sd 0.25
  first    first-time sponsor                                 N04 not trusted: 0   sd 0.25
  lev_cyc  (leverage - 5) in sectors 1, 4, 6                  N05 0.405            sd 0.20
  lev_non  (leverage - 5) in the other sectors                N05 halved           sd 0.20
  prem     log(entry / sector median) / log(1.25)             N07 log(1.4)         sd 0.15
  lgp      log2(gp_commitment / 2)                            N12 halved (n=48)    sd 0.25
  dfr      clip((deal_to_fund - 0.10) / 0.05, 0, 2)           N11 0.75 * log(1.6)  sd 0.25
  sector   eight indicators, shrunk toward 0                                       sd 0.25
"""

import numpy as np

_LOG2 = np.log(2.0)
_NAMES = ["lrd", "rd_miss", "lsb", "spq", "first", "lev_cyc", "lev_non", "prem", "lgp", "dfr"]
_PRIOR_MEAN = np.array([0.405, -0.431, 0.458, 0.788, 0.0, 0.405, 0.203, 0.336, -0.40, 0.35])
_PRIOR_SD = np.array([0.20, 0.20, 0.25, 0.25, 0.25, 0.20, 0.20, 0.15, 0.25, 0.25])
_SECTOR_SD = 0.25
_BASE_RATE = 0.30
_INTERCEPT_SD = 0.75
_CYCLICAL = (1, 4, 6)


def _features(t):
    n = t["deal_id"].shape[0]
    rd = np.asarray(t["response_days"], float)
    miss = np.isnan(rd)
    lrd = np.where(miss, 0.0, np.log(np.where(miss, 6.0, np.maximum(rd, 0.5)) / 6.0) / _LOG2)
    lsb = np.log(np.maximum(np.asarray(t["syndicate_breadth"], float), 1.0) / 2.0) / _LOG2
    q = np.asarray(t["sponsor_prior_quartile"], float)
    first = np.isnan(q)
    spq = np.where(first, 0.5, (np.where(first, 2.5, q) - 1.0) / 3.0)
    sector = np.asarray(t["sector"]).astype(int)
    cyc = np.isin(sector, _CYCLICAL).astype(float)
    lev = np.asarray(t["leverage"], float) - 5.0
    lev = np.where(np.isnan(lev), 0.0, lev)
    em = np.asarray(t["entry_multiple"], float)
    sm = np.asarray(t["sector_median_multiple"], float)
    prem = np.log(np.maximum(em, 1e-6) / np.maximum(sm, 1e-6)) / np.log(1.25)
    prem = np.where(np.isfinite(prem), prem, 0.0)
    gp = np.asarray(t["gp_commitment"], float)
    lgp = np.log(np.maximum(np.where(np.isnan(gp), 2.0, gp), 0.05) / 2.0) / _LOG2
    dfr = np.asarray(t["deal_to_fund_ratio"], float)
    dfr = np.clip((np.where(np.isnan(dfr), 0.05, dfr) - 0.10) / 0.05, 0.0, 2.0)
    cols = [lrd, miss.astype(float), lsb, spq, first.astype(float), lev * cyc, lev * (1.0 - cyc), prem, lgp, dfr]
    X = np.column_stack(cols)
    S = np.zeros((n, 8))
    ok = (sector >= 0) & (sector < 8)
    S[np.arange(n)[ok], sector[ok]] = 1.0
    return X, S


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _map_fit(A, y, mean, sd):
    """Newton iterations for the posterior mode; returns the mode and the posterior covariance."""
    prec = 1.0 / sd ** 2
    b = mean.copy()
    for _ in range(50):
        if A.shape[0]:
            p = _sigmoid(A @ b)
            g = A.T @ (p - y) + prec * (b - mean)
            H = (A * (p * (1.0 - p))[:, None]).T @ A + np.diag(prec)
        else:
            g = prec * (b - mean)
            H = np.diag(prec)
        step = np.linalg.solve(H, g)
        b = b - step
        if np.max(np.abs(step)) < 1e-9:
            break
    if A.shape[0]:
        p = _sigmoid(A @ b)
        H = (A * (p * (1.0 - p))[:, None]).T @ A + np.diag(prec)
    else:
        H = np.diag(prec)
    return b, np.linalg.inv(H)


def predict(history, current):
    n = current["deal_id"].shape[0]
    Xh, Sh = _features(history)
    Xc, Sc = _features(current)
    centre = np.vstack([Xh, Xc]).mean(axis=0)
    Xh = Xh - centre
    Xc = Xc - centre
    Ah = np.column_stack([np.ones(Xh.shape[0]), Xh, Sh])
    Ac = np.column_stack([np.ones(n), Xc, Sc])
    mean = np.concatenate([[np.log(_BASE_RATE / (1.0 - _BASE_RATE))], _PRIOR_MEAN, np.zeros(8)])
    sd = np.concatenate([[_INTERCEPT_SD], _PRIOR_SD, np.full(8, _SECTOR_SD)])
    loss = np.asarray(history["loss"], float)
    known = ~np.isnan(loss)
    b, cov = _map_fit(Ah[known], loss[known], mean, sd)
    eta = Ac @ b
    var = np.einsum("ij,jk,ik->i", Ac, cov, Ac)
    p = _sigmoid(eta / np.sqrt(1.0 + np.pi * var / 8.0))
    return np.clip(p, 0.001, 0.999)
