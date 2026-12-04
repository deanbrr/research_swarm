"""Seat I.8 finalist. Scorecard-style probability that a co-investment loses capital.

Credit-scorecard practice for few, slow outcomes:
  * characteristics are transformed the way the research notes state their effects (per doubling,
    per turn, per quartile step, hinge), not classed empirically;
  * the weights start from the notes' odds ratios weighted by provenance (large multi-variable
    samples at face value, small-sample claims halved, opinion / other-segment / one-variable
    claims at zero, the leverage claim only in the three sectors it was measured in) and are
    updated on matured history only, by two simple members with the same prior:
      - index member: regression of the capped log multiple (year random effect), mapped to
        log-odds by the logistic scale of its residual;
      - flag member: penalised logit of the loss flag;
    both carry a shrunk sector effect; the probability is the plain average of the two;
  * the level is the pooled loss rate of the matured deals (the incumbent's level).
Learns from `history` alone: walk-forward on every split.
"""
import math

import numpy as np

_LN = math.log
# columns:    prem25      gp_log2            synd_log2         quart_steps      first_time  resp_log2  no_request
#             lev_146     lev_other  dtf_hinge  dtd_halvings  roll10
_PRIOR_MEAN = np.array([_LN(1.4), 0.5 * _LN(0.45), 0.5 * _LN(2.5), _LN(2.2) / 3.0, 0.0, _LN(1.5), _LN(0.65),
                        _LN(1.5), 0.0, _LN(1.6), 0.0, 0.0])
_PRIOR_SD = 0.6 * np.array([0.15, 0.25, 0.25, 0.10, 0.25, 0.15, 0.20,
                            0.15, 0.15, 0.20, 0.15, 0.07])
_K = _PRIOR_MEAN.shape[0]
_PEN_YEAR = 18.0      # (residual sd / year-effect sd)^2 on the log multiple
_PEN_SECTOR = 36.0    # (residual sd / sector-effect sd)^2 on the log multiple
_SD_SECTOR = 0.30     # sector effect in log-odds units, flag member
_SIG0 = 0.62          # starting residual sd of the capped log multiple
_LOGIS = 0.5513       # sqrt(3) / pi: logistic scale per unit of standard deviation


def _f(d, k):
    return np.asarray(d[k], dtype=float)


def _feat(d):
    prem = np.log(np.maximum(_f(d, "entry_multiple"), 0.1) / np.maximum(_f(d, "sector_median_multiple"), 0.1)) / _LN(1.25)
    gp = np.log2(np.maximum(_f(d, "gp_commitment"), 0.05) / 2.0)
    synd = np.log2(np.maximum(_f(d, "syndicate_breadth"), 1.0) / 2.0)
    q = _f(d, "sponsor_prior_quartile")
    qm = np.isnan(q)
    qs = np.where(qm, 0.0, np.where(qm, 2.5, q) - 2.5)
    r = _f(d, "response_days")
    rm = np.isnan(r)
    rl = np.where(rm, 0.0, np.log2(np.maximum(np.where(rm, 6.0, r), 0.5) / 6.0))
    lev = np.clip(_f(d, "leverage") - 5.0, -3.5, 4.0)
    sec = _f(d, "sector")
    in146 = (sec == 1) | (sec == 4) | (sec == 6)
    dtf = (np.clip(_f(d, "deal_to_fund_ratio"), 0.10, 0.20) - 0.10) / 0.05
    dtd = -np.log2(np.maximum(_f(d, "days_to_decide"), 1.0) / 15.0)
    mr = _f(d, "management_rollover")
    mm = np.isnan(mr)
    roll = np.where(mm, 0.0, (np.where(mm, 35.0, mr) - 35.0) / 10.0)
    X = np.column_stack([np.clip(prem, -3.0, 3.0), np.clip(gp, -3.5, 3.0), np.clip(synd, -1.0, 3.5), qs, qm * 1.0,
                         np.clip(rl, -3.0, 3.5), rm * 1.0, lev * in146, lev * (~in146), dtf,
                         np.clip(dtd, -3.0, 3.0), np.clip(roll, -3.5, 6.0)])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def _sec_dummies(d):
    sec = _f(d, "sector")
    return np.column_stack([(sec == s) * 1.0 for s in range(8)])


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _match(eta_h, rate, eta_c):
    """Level c0 with mean(expit(c0 + eta_h)) == rate over matured deals, applied to the current deals."""
    rate = min(max(rate, 0.02), 0.98)
    lo, hi = -20.0, 20.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _expit(mid + eta_h).mean() < rate:
            lo = mid
        else:
            hi = mid
    return _expit(0.5 * (lo + hi) + eta_c)


def _index_eta(Xh, zh, yrh, Sh, Xc, Sc):
    n = Xh.shape[0]
    years = np.unique(yrh)
    D = np.column_stack([np.ones((n, 1)), Xh, np.column_stack([(yrh == v) * 1.0 for v in years]), Sh])
    pen = np.concatenate([np.zeros(1), 1.0 / (_LOGIS * _PRIOR_SD) ** 2, np.full(len(years), _PEN_YEAR),
                          np.full(8, _PEN_SECTOR)])
    sigma = _SIG0
    theta = None
    for _ in range(3):
        s = _LOGIS * sigma
        tgt = np.zeros(D.shape[1])
        tgt[1:1 + _K] = -s * _PRIOR_MEAN
        A = D.T @ D + np.diag(pen)
        A[0, 0] += 1e-9
        theta = np.linalg.solve(A, D.T @ zh + pen * tgt)
        res = zh - D @ theta
        sigma = math.sqrt((20.0 * _SIG0 ** 2 + float(res @ res)) / (20.0 + n))
    s = _LOGIS * sigma
    g = theta[1:1 + _K]
    se = theta[-8:]
    return -(Xh @ g + Sh @ se) / s, -(Xc @ g + Sc @ se) / s


def _logit_eta(Xh, yh, Sh, Xc, Sc):
    n = Xh.shape[0]
    rate = min(max(float(yh.mean()), 0.05), 0.95)
    D = np.column_stack([np.ones((n, 1)), Xh, Sh])
    prec = np.concatenate([np.array([1.0 / 9.0]), 1.0 / _PRIOR_SD ** 2, np.full(8, 1.0 / _SD_SECTOR ** 2)])
    mean = np.concatenate([np.array([_LN(rate / (1.0 - rate))]), _PRIOR_MEAN, np.zeros(8)])
    b = mean.copy()

    def obj(bb):
        e = D @ bb
        return float(np.sum(np.logaddexp(0.0, e) - yh * e) + 0.5 * np.sum(prec * (bb - mean) ** 2))

    cur = obj(b)
    for _ in range(60):
        p = _expit(D @ b)
        grad = D.T @ (p - yh) + prec * (b - mean)
        H = D.T @ (D * (p * (1.0 - p))[:, None]) + np.diag(prec)
        step = np.linalg.solve(H, grad)
        t = 1.0
        nb, val = b, cur
        while t > 1e-4:
            nb = b - t * step
            val = obj(nb)
            if val <= cur + 1e-12:
                break
            t *= 0.5
        if t <= 1e-4:
            break
        b = nb
        done = abs(cur - val) < 1e-10
        cur = val
        if done:
            break
    beta = b[1:1 + _K]
    return Xh @ beta + Sh @ b[-8:], Xc @ beta + Sc @ b[-8:]


def predict(history, current):
    n_cur = np.asarray(current["deal_id"]).shape[0]
    loss = _f(history, "loss")
    known = ~np.isnan(loss)
    if int(known.sum()) < 1:
        return np.full(n_cur, 0.5)
    yh = loss[known]
    rate = float(yh.mean())
    if int(known.sum()) < 5:
        return np.full(n_cur, rate)
    Xh = _feat(history)[known]
    Xc = _feat(current)
    Sh = _sec_dummies(history)[known]
    Sc = _sec_dummies(current)
    zh = np.log(np.clip(np.nan_to_num(_f(history, "multiple")[known], nan=1.0), 0.2, 8.0))
    yrh = _f(history, "year")[known]
    eh, ec = _index_eta(Xh, zh, yrh, Sh, Xc, Sc)
    p_index = _match(eh, rate, ec)
    eh, ec = _logit_eta(Xh, yh, Sh, Xc, Sc)
    p_flag = _match(eh, rate, ec)
    p = 0.5 * (p_index + p_flag)
    p = np.where(np.isfinite(p), p, rate)
    return np.clip(p, 0.02, 0.95)
