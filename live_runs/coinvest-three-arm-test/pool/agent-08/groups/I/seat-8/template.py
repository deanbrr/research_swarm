"""Seat I.8. Scorecard-style probability that a co-investment loses capital.

Characteristics are transformed the way the research notes state their effects (per doubling,
per turn, per step, hinge). Weights start from provenance-weighted note odds ratios and are
updated on matured history only: a regression of the capped log multiple (index member) and a
penalised logit (flag member). The level is the pooled loss rate of the matured deals.
"""
import math

import numpy as np

CFG = {"mode": "avg", "loyo": False, "sector": False, "c1": 1.0, "prior_scale": 1.0, "prior_mean": "vetted"}

_LN = math.log
#            prem25      gp_log2      synd_log2    quart_steps      first_time   resp_log2    no_request
#            lev_146     lev_other    dtf_hinge    dtd_halvings     roll10
_FACE = np.array([_LN(1.4), _LN(0.45), _LN(2.5), _LN(2.2) / 3.0, _LN(0.7), _LN(1.5), _LN(0.65),
                  _LN(1.5), _LN(1.5), _LN(1.6), _LN(1.4), _LN(0.8)])
_VET = np.array([_LN(1.4), 0.5 * _LN(0.45), 0.5 * _LN(2.5), _LN(2.2) / 3.0, 0.0, _LN(1.5), _LN(0.65),
                 _LN(1.5), 0.0, _LN(1.6), 0.0, 0.0])
_SD = np.array([0.15, 0.25, 0.25, 0.10, 0.25, 0.15, 0.20,
                0.15, 0.15, 0.20, 0.15, 0.07])
_K = _FACE.shape[0]
_PEN_YEAR = 18.0      # (resid sd / year-effect sd)^2 on the log multiple
_PEN_SECTOR = 36.0    # (resid sd / sector-effect sd)^2 on the log multiple
_SD_SECTOR = 0.30     # sector effect, log-odds units, flag member
_SIG0 = 0.62
_LOGIS = 0.5513       # sqrt(3)/pi: logistic scale per unit of standard deviation
_TRAIN = {}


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
    lev = _f(d, "leverage") - 5.0
    sec = _f(d, "sector")
    in146 = (sec == 1) | (sec == 4) | (sec == 6)
    dtf = (np.clip(_f(d, "deal_to_fund_ratio"), 0.10, 0.20) - 0.10) / 0.05
    dtd = -np.log2(np.maximum(_f(d, "days_to_decide"), 1.0) / 15.0)
    mr = _f(d, "management_rollover")
    mm = np.isnan(mr)
    roll = np.where(mm, 0.0, (np.where(mm, 35.0, mr) - 35.0) / 10.0)
    X = np.column_stack([np.clip(prem, -3.0, 3.0), np.clip(gp, -3.5, 3.0), np.clip(synd, -1.0, 3.5), qs, qm * 1.0,
                         np.clip(rl, -3.0, 3.5), rm * 1.0, np.clip(lev, -3.5, 4.0) * in146,
                         np.clip(lev, -3.5, 4.0) * (~in146), dtf, np.clip(dtd, -3.0, 3.0), np.clip(roll, -3.5, 6.0)])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def _sec_dummies(d):
    sec = _f(d, "sector")
    return np.column_stack([(sec == s) * 1.0 for s in range(8)])


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _match(eta_h, rate, eta_c, c1):
    """Level c0 with mean(expit(c0 + c1 * eta_h)) == rate, applied to the current deals."""
    rate = min(max(rate, 0.02), 0.98)
    lo, hi = -20.0, 20.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _expit(mid + c1 * eta_h).mean() < rate:
            lo = mid
        else:
            hi = mid
    return _expit(0.5 * (lo + hi) + c1 * eta_c)


def _index_eta(Xh, zh, yrh, Sh, Xc, Sc, m, sd, sector):
    n = Xh.shape[0]
    years = np.unique(yrh)
    cols = [np.ones((n, 1)), Xh, np.column_stack([(yrh == v) * 1.0 for v in years])]
    pen = [np.zeros(1), 1.0 / (_LOGIS * sd) ** 2, np.full(len(years), _PEN_YEAR)]
    if sector:
        cols.append(Sh)
        pen.append(np.full(8, _PEN_SECTOR))
    D = np.column_stack(cols)
    pen = np.concatenate(pen)
    sigma = _SIG0
    theta = None
    for _ in range(3):
        s = _LOGIS * sigma
        tgt = np.zeros(D.shape[1])
        tgt[1:1 + _K] = -s * m
        A = D.T @ D + np.diag(pen)
        A[0, 0] += 1e-9
        theta = np.linalg.solve(A, D.T @ zh + pen * tgt)
        res = zh - D @ theta
        sigma = math.sqrt((20.0 * _SIG0 ** 2 + float(res @ res)) / (20.0 + n))
    s = _LOGIS * sigma
    g = theta[1:1 + _K]
    eh = -(Xh @ g) / s
    ec = -(Xc @ g) / s
    if sector:
        se = theta[-8:]
        eh = eh - (Sh @ se) / s
        ec = ec - (Sc @ se) / s
    return eh, ec


def _logit_eta(Xh, yh, Sh, Xc, Sc, m, sd, sector):
    n = Xh.shape[0]
    rate = min(max(float(yh.mean()), 0.05), 0.95)
    cols = [np.ones((n, 1)), Xh]
    prec = [np.array([1.0 / 9.0]), 1.0 / sd ** 2]
    mean = [np.array([_LN(rate / (1.0 - rate))]), m]
    if sector:
        cols.append(Sh)
        prec.append(np.full(8, 1.0 / _SD_SECTOR ** 2))
        mean.append(np.zeros(8))
    D = np.column_stack(cols)
    prec = np.concatenate(prec)
    mean = np.concatenate(mean)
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
    eh = Xh @ beta
    ec = Xc @ beta
    if sector:
        eh = eh + Sh @ b[-8:]
        ec = ec + Sc @ b[-8:]
    return eh, ec


_CLASS_CAT = ("sector", "region", "fee_terms", "auction_rounds", "advisor_tier", "board_seats")
_CLASS_CAT_MISS = ("sponsor_prior_quartile",)
_CLASS_CONT = ("gp_commitment", "days_to_decide", "syndicate_breadth", "data_room_size", "deck_pages", "site_visits",
               "deal_to_fund_ratio", "leverage", "entry_multiple", "sector_median_multiple", "management_rollover",
               "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure", "company_age", "employees",
               "entry_premium")
_CLASS_CONT_MISS = ("response_days",)


def _class_eta(hist, known, cur, yh):
    """RiskCalc-style: each field replaced by its own (smoothed) loss-frequency class, equal weights."""
    n = int(known.sum())
    nc = _f(cur, "deal_id").shape[0]
    p = min(max(float(yh.mean()), 0.02), 0.98)
    base = _LN(p / (1.0 - p))
    k = 20.0
    Sh = np.zeros(n)
    Sc = np.zeros(nc)

    def get(d, name):
        if name == "entry_premium":
            return _f(d, "entry_multiple") / np.maximum(_f(d, "sector_median_multiple"), 0.1)
        return _f(d, name)

    def add(ch, cc):
        # ch, cc: integer class ids (>= 0), -1 means "no class: average value"
        for c in np.unique(ch[ch >= 0]):
            mh = ch == c
            nn = float(mh.sum())
            ll = float(yh[mh].sum())
            woe_c = _LN((ll + k * p) / (nn - ll + k * (1.0 - p))) - base
            Sc[cc == c] += woe_c
            lo = (ll - yh[mh] + k * p) / (nn - 1.0 - (ll - yh[mh]) + k * (1.0 - p))
            Sh[mh] += np.log(lo) - base

    for name in _CLASS_CAT + _CLASS_CAT_MISS:
        xh = get(hist, name)[known]
        xc = get(cur, name)
        miss = -1.0 if name in _CLASS_CAT else 99.0
        add(np.where(np.isnan(xh), miss, xh).astype(int), np.where(np.isnan(xc), miss, xc).astype(int))
    for name in _CLASS_CONT + _CLASS_CONT_MISS:
        xh = get(hist, name)[known]
        xc = get(cur, name)
        ok = ~np.isnan(xh)
        if ok.sum() < 9:
            continue
        q1, q2 = np.percentile(xh[ok], [100.0 / 3.0, 200.0 / 3.0])
        miss = -1 if name in _CLASS_CONT else 3

        def cls(x):
            c = np.where(x <= q1, 0, np.where(x <= q2, 1, 2))
            return np.where(np.isnan(x), miss, c).astype(int)

        add(cls(xh), cls(xc))
    # common multiplier: logit of the flag on the leave-one-out score, prior N(0.5, 0.5^2), clipped to [0, 1.5]
    b0, b1 = base, 0.5
    for _ in range(50):
        pr = _expit(b0 + b1 * Sh)
        w = pr * (1.0 - pr)
        g0 = float(np.sum(pr - yh))
        g1 = float(np.sum((pr - yh) * Sh)) + (b1 - 0.5) / 0.25
        h00 = float(w.sum()) + 1e-6
        h01 = float((w * Sh).sum())
        h11 = float((w * Sh * Sh).sum()) + 1.0 / 0.25
        det = h00 * h11 - h01 * h01
        d0 = (h11 * g0 - h01 * g1) / det
        d1 = (h00 * g1 - h01 * g0) / det
        b0 -= d0
        b1 -= d1
        if abs(d0) + abs(d1) < 1e-10:
            break
    b1 = min(max(b1, 0.0), 1.5)
    return b1 * Sh, b1 * Sc


def fit(train):
    _TRAIN.clear()
    for key in train:
        _TRAIN[key] = np.asarray(train[key]).copy()


def predict(history, current):
    n_cur = np.asarray(current["deal_id"]).shape[0]
    hist = history
    if CFG["loyo"] and _TRAIN:
        # diagnostic only (dev split): train on the public table minus the decision year being scored
        year = int(np.asarray(current["year"])[0])
        keep = np.asarray(_TRAIN["year"]) != year
        hist = {key: np.asarray(_TRAIN[key])[keep] for key in _TRAIN}
    loss = _f(hist, "loss")
    known = ~np.isnan(loss)
    if int(known.sum()) < 1:
        return np.full(n_cur, 0.5)
    yh = loss[known]
    rate = float(yh.mean())
    mode = CFG["mode"]
    if mode == "const" or int(known.sum()) < 5:
        return np.full(n_cur, rate)
    Xh = _feat(hist)[known]
    Xc = _feat(current)
    c1 = float(CFG["c1"])
    if mode == "notes_face":
        return np.clip(_match(Xh @ _FACE, rate, Xc @ _FACE, c1), 0.001, 0.999)
    if mode == "notes_vetted":
        return np.clip(_match(Xh @ _VET, rate, Xc @ _VET, c1), 0.001, 0.999)
    if mode == "class":
        eh, ec = _class_eta(hist, known, current, yh)
        return np.clip(_match(eh, rate, ec, 1.0), 0.001, 0.999)
    sd = _SD * float(CFG["prior_scale"])
    pm = _VET if CFG.get("prior_mean", "vetted") == "vetted" else np.zeros(_K)
    sector = bool(CFG["sector"])
    Sh = _sec_dummies(hist)[known]
    Sc = _sec_dummies(current)
    out = []
    if mode in ("index", "avg", "avg3"):
        zh = np.log(np.clip(np.nan_to_num(_f(hist, "multiple")[known], nan=1.0), 0.2, 8.0))
        yrh = _f(hist, "year")[known]
        eh, ec = _index_eta(Xh, zh, yrh, Sh, Xc, Sc, pm, sd, sector)
        out.append(_match(eh, rate, ec, c1))
    if mode in ("logit", "avg", "avg3"):
        eh, ec = _logit_eta(Xh, yh, Sh, Xc, Sc, pm, sd, sector)
        out.append(_match(eh, rate, ec, c1))
    if mode == "avg3":
        out.append(_match(Xh @ _VET, rate, Xc @ _VET, c1))
    p = np.mean(np.vstack(out), axis=0)
    p = np.where(np.isfinite(p), p, rate)
    return np.clip(p, 0.02, 0.95)
