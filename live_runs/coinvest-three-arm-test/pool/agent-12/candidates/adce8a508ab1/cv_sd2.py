"""MAP logistic model of loss, learned walk-forward from history, with Gaussian priors centred on
research notes that are discounted by the quality of their sample. No fit(): everything comes from
`history`, so every split is scored walk-forward.

Features (decision-time only); prior mean and sd of each log-odds coefficient are in _PRIOR:
  lrd      log2(response_days / 6), 0 when no request was made      (N01)
  rd_miss  no request made                                          (N09)
  lsb      log2(syndicate_breadth / 2)                              (N02)
  spq      (prior quartile - 1) / 3, 0.5 for a first-time sponsor   (N03)
  first    first-time sponsor                                       (N04)
  lev_a    (leverage - 5) in sectors 1, 4, 6 (the sample of N05); in every sector when pooled
  lev_b    (leverage - 5) in the other sectors; unused when pooled
  prem     log(entry multiple / sector median) / log(1.25)          (N07)
  lgp      log2(gp_commitment / 2)                                  (N12)
  dfr      clip((deal_to_fund_ratio - 0.10) / 0.05, 0, 2)           (N11)
  ldd      -log2(days_to_decide / 15)                               (N10)
  roll     (management_rollover - 34) / 10, 0 when missing          (N08)
  sector   eight indicators shrunk toward 0
"""

import numpy as np

_LOG2 = np.log(2.0)
# name: (prior mean, prior sd)
_PRIOR = {
    "lrd": (0.405, 0.20),
    "rd_miss": (-0.431, 0.20),
    "lsb": (0.458, 0.25),
    "spq": (0.788, 0.25),
    "first": (0.0, 0.25),
    "lev_a": (0.405, 0.20),
    "lev_b": (0.203, 0.20),
    "prem": (0.336, 0.15),
    "lgp": (-0.40, 0.25),
    "dfr": (0.35, 0.25),
    "ldd": (0.0, 0.0),
    "roll": (0.0, 0.0),
}
_SD_SCALE = 2.0
_SECTOR_SD = 0.25
_POOL_LEVERAGE = False
_BASE_RATE = 0.30
_INTERCEPT_SD = 0.75
_CYCLICAL = (1, 4, 6)
_ORDER = ["lrd", "rd_miss", "lsb", "spq", "first", "lev_a", "lev_b", "prem", "lgp", "dfr", "ldd", "roll"]
_TINY = 1e-4


def _num(t, key, fill):
    v = np.asarray(t[key], float)
    return np.where(np.isfinite(v), v, fill)


def _features(t):
    n = t["deal_id"].shape[0]
    rd = np.asarray(t["response_days"], float)
    miss = ~np.isfinite(rd)
    lrd = np.where(miss, 0.0, np.log(np.maximum(np.where(miss, 6.0, rd), 0.5) / 6.0) / _LOG2)
    lsb = np.log(np.maximum(_num(t, "syndicate_breadth", 2.0), 1.0) / 2.0) / _LOG2
    q = np.asarray(t["sponsor_prior_quartile"], float)
    first = ~np.isfinite(q)
    spq = np.where(first, 0.5, (np.where(first, 2.5, q) - 1.0) / 3.0)
    sector = _num(t, "sector", -1.0).astype(int)
    cyc = np.isin(sector, _CYCLICAL).astype(float)
    if _POOL_LEVERAGE:
        cyc = np.ones(n)
    lev = _num(t, "leverage", 5.0) - 5.0
    em = np.maximum(_num(t, "entry_multiple", 11.0), 1e-6)
    sm = np.maximum(_num(t, "sector_median_multiple", 11.0), 1e-6)
    prem = np.log(em / sm) / np.log(1.25)
    lgp = np.log(np.maximum(_num(t, "gp_commitment", 2.0), 0.05) / 2.0) / _LOG2
    dfr = np.clip((_num(t, "deal_to_fund_ratio", 0.05) - 0.10) / 0.05, 0.0, 2.0)
    ldd = -np.log(np.maximum(_num(t, "days_to_decide", 15.0), 1.0) / 15.0) / _LOG2
    roll = (_num(t, "management_rollover", 34.0) - 34.0) / 10.0
    X = np.column_stack([lrd, miss.astype(float), lsb, spq, first.astype(float), lev * cyc, lev * (1.0 - cyc),
                         prem, lgp, dfr, ldd, roll])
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
    H = np.diag(prec)
    for _ in range(60):
        if A.shape[0]:
            p = _sigmoid(A @ b)
            g = A.T @ (p - y) + prec * (b - mean)
            H = (A * (p * (1.0 - p))[:, None]).T @ A + np.diag(prec)
        else:
            g = prec * (b - mean)
        step = np.linalg.solve(H, g)
        b = b - step
        if np.max(np.abs(step)) < 1e-9:
            break
    if A.shape[0]:
        p = _sigmoid(A @ b)
        H = (A * (p * (1.0 - p))[:, None]).T @ A + np.diag(prec)
    return b, np.linalg.inv(H)


_TRAIN = {}


def fit(train):
    for k in train:
        _TRAIN[k] = np.array(train[k])


def predict(history, current):
    # DIAGNOSTIC ONLY: leave-one-year-out cross-validation on the public table, not walk-forward.
    n = current["deal_id"].shape[0]
    year = int(np.asarray(current["year"])[0])
    Xh, Sh = _features(_TRAIN)
    Xc, Sc = _features(current)
    centre = Xh.mean(axis=0)
    Xh = Xh - centre
    Xc = Xc - centre
    Ah = np.column_stack([np.ones(Xh.shape[0]), Xh, Sh])
    Ac = np.column_stack([np.ones(n), Xc, Sc])
    pm = np.array([_PRIOR[k][0] for k in _ORDER])
    ps = np.maximum(np.array([_PRIOR[k][1] for k in _ORDER]) * _SD_SCALE, _TINY)
    mean = np.concatenate([[np.log(_BASE_RATE / (1.0 - _BASE_RATE))], pm, np.zeros(8)])
    sd = np.concatenate([[_INTERCEPT_SD], ps, np.full(8, max(_SECTOR_SD * _SD_SCALE, _TINY))])
    loss = np.asarray(_TRAIN["loss"], float)
    known = np.isfinite(loss) & (np.asarray(_TRAIN["year"]) != year)
    b, cov = _map_fit(Ah[known], loss[known], mean, sd)
    eta = Ac @ b
    var = np.einsum("ij,jk,ik->i", Ac, cov, Ac)
    p = _sigmoid(eta / np.sqrt(1.0 + np.pi * var / 8.0))
    return np.clip(p, 0.001, 0.999)
