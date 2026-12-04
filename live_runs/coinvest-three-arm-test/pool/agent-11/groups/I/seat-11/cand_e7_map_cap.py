"""Slopes learned from the known outcomes under a prior centred on the haircut note slopes, each boxed between zero and its haircut slope."""

CFG = {'clamp': 'haircut',
 'mode': 'map',
 'mult': {'n01': 0.825,
          'n02': 0.375,
          'n03': 0.825,
          'n04': 0.4125,
          'n05': 0.4125,
          'n05o': 0.4125,
          'n07': 0.825,
          'n08': 0.375,
          'n09': 0.825,
          'n10': 0.375,
          'n11': 0.825,
          'n12': 0.375},
 'prior_sd': 0.15}

import numpy as np
from scipy.optimize import minimize

# Log odds ratios stated by the research notes, each on its note's own scale.
_NOTE = {
    "n01": np.log(1.5),    # response_days, per doubling, among deals with a request
    "n09": np.log(0.65),   # no request, against a six-day answer
    "n02": np.log(2.5),    # syndicate_breadth, per doubling
    "n03": np.log(2.2),    # sponsor_prior_quartile, bottom against top (three equal steps)
    "n04": np.log(0.7),    # first-time sponsor against established
    "n05": np.log(1.5),    # leverage, per turn
    "n07": np.log(1.4),    # entry multiple over sector median, per 25% premium
    "n08": np.log(0.8),    # management_rollover, per 10 points
    "n10": np.log(1.4),    # days_to_decide, per halving
    "n11": np.log(1.6),    # deal_to_fund_ratio, per 5 points between 10% and 20%
    "n12": np.log(0.45),   # gp_commitment, per doubling
}
_ORDER = ["n01", "n09", "n02", "n03", "n04", "n05", "n07", "n08", "n10", "n11", "n12"]
_CYCLICAL = (1, 4, 6)      # the sectors of note N05's sample
_FALLBACKS = [0]           # calls that fell back to the running loss rate (expected: none)


def _f(d, key):
    return np.asarray(d[key], dtype=float)


def _raw_features(d):
    """One column per note, on the note's scale. NaN where the signal is not reported."""
    rd = _f(d, "response_days")
    asked = np.isfinite(rd)
    q = _f(d, "sponsor_prior_quartile")
    has = np.isfinite(q)
    n = rd.shape[0]
    cols = {}
    cols["n01"] = np.where(asked, np.log2(np.maximum(np.where(asked, rd, 6.0), 0.5) / 6.0), 0.0)
    cols["n09"] = (~asked).astype(float)
    cols["n02"] = np.log2(np.maximum(_f(d, "syndicate_breadth"), 1.0) / 2.0)
    cols["n03"] = np.where(has, (np.where(has, q, 2.5) - 2.5) / 3.0, 0.0)
    cols["n04"] = (~has).astype(float)
    cols["n05"] = _f(d, "leverage") - 5.0
    em = np.maximum(_f(d, "entry_multiple"), 0.1)
    sm = np.maximum(_f(d, "sector_median_multiple"), 0.1)
    cols["n07"] = np.log(em / sm) / np.log(1.25)
    cols["n08"] = _f(d, "management_rollover") / 10.0
    cols["n10"] = -np.log2(np.maximum(_f(d, "days_to_decide"), 1.0) / 15.0)
    cols["n11"] = (np.clip(_f(d, "deal_to_fund_ratio"), 0.10, 0.20) - 0.10) / 0.05
    cols["n12"] = np.log2(np.maximum(_f(d, "gp_commitment"), 0.05) / 2.0)
    names = list(_ORDER)
    slopes = [CFG["mult"][k] * _NOTE[k] for k in names]
    bounds = [_NOTE[k] for k in names]
    if CFG.get("split_n05"):
        cyc = np.isin(np.asarray(d["sector"]), _CYCLICAL)
        lev = cols["n05"]
        cols["n05"] = np.where(cyc, lev, 0.0)
        cols["n05o"] = np.where(cyc, 0.0, lev)
        names.append("n05o")
        slopes.append(CFG["mult"]["n05o"] * _NOTE["n05"])
        bounds.append(_NOTE["n05"])
    X = np.column_stack([cols[k] for k in names]) if n else np.zeros((0, len(names)))
    return X, np.array(slopes, dtype=float), np.array(bounds, dtype=float)


def _standardise(Xh, Xc):
    """Centre and scale on every deal offered so far (history and the current quarter)."""
    allx = np.vstack([Xh, Xc])
    allx = np.where(np.isfinite(allx), allx, np.nan)
    with np.errstate(all="ignore"):
        mu = np.nanmean(allx, axis=0)
        sd = np.nanstd(allx, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)

    def z(X):
        Z = (X - mu) / sd
        Z = np.where(np.isfinite(Z), Z, 0.0)          # not reported: the centre, no tilt
        return np.clip(Z, -4.0, 4.0)

    return z(Xh), z(Xc), sd


def _sigmoid(t):
    return 1.0 / (1.0 + np.exp(-np.clip(t, -30.0, 30.0)))


def _intercept(offset, y):
    """Maximum-likelihood intercept given a fixed tilt: the running loss rate, on the logit scale."""
    if y.shape[0] == 0:
        return 0.0
    rate = min(max(float(y.mean()), 0.5 / (y.shape[0] + 1.0)), 1.0 - 0.5 / (y.shape[0] + 1.0))
    a = float(np.log(rate / (1.0 - rate)))
    for _ in range(50):
        p = _sigmoid(a + offset)
        g = float(np.sum(p - y))
        h = float(np.sum(p * (1.0 - p)))
        if h < 1e-9:
            break
        step = g / h
        a -= max(min(step, 2.0), -2.0)
        if abs(step) < 1e-10:
            break
    return a


def _map_fit(Z, y, m, s, lo, hi):
    """Logistic regression of the known outcomes with a normal prior N(m, s^2) on each
    standardised slope and a free intercept. Optional box [lo, hi] on the slopes."""
    k = Z.shape[1]
    a0 = _intercept(Z @ m, y)
    x0 = np.concatenate([[a0], m])
    prec = 1.0 / (s * s)

    def fun(v):
        t = v[0] + Z @ v[1:]
        nll = float(np.sum(np.logaddexp(0.0, t) - y * t))
        dv = v[1:] - m
        pen = 0.5 * float(np.sum(prec * dv * dv))
        p = _sigmoid(t)
        r = p - y
        g = np.concatenate([[r.sum()], Z.T @ r + prec * dv])
        return nll + pen, g

    bnds = [(None, None)] + [(float(l), float(h)) for l, h in zip(lo, hi)]
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bnds,
                   options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8})
    v = res.x if np.all(np.isfinite(res.x)) else x0
    return float(v[0]), np.asarray(v[1:], dtype=float)


def _latent_fit(Z, lm, m, s, lo, hi):
    """Slopes from the continuous outcome. log multiple = location - scale * (Z b) + scale * e with
    e standard logistic, so that P(log multiple < 0) = sigmoid(a + Z b): b is in log-odds units and
    takes the same prior N(m, s^2) as the logistic regression. Concave in (1/scale, a, b)."""
    n = Z.shape[0]
    sd = float(np.std(lm)) if n > 1 else 0.7
    tau0 = 1.0 / max(0.5513 * sd, 0.05)
    b0 = np.clip(m, lo, hi)
    a0 = -tau0 * float(np.mean(lm)) - float(np.mean(Z @ b0))
    x0 = np.concatenate([[tau0, a0], b0])
    prec = 1.0 / (s * s)

    def fun(v):
        tau = v[0]
        e = tau * lm + v[1] + Z @ v[2:]
        dv = v[2:] - m
        nll = float(np.sum(e + 2.0 * np.logaddexp(0.0, -e))) - n * float(np.log(tau)) + 0.5 * float(np.sum(prec * dv * dv))
        g = 2.0 * _sigmoid(e) - 1.0
        grad = np.concatenate([[float(g @ lm) - n / tau, float(g.sum())], Z.T @ g + prec * dv])
        return nll, grad

    bnds = [(0.05, 50.0), (None, None)] + [(float(l), float(h)) for l, h in zip(lo, hi)]
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bnds,
                   options={"maxiter": 1000, "ftol": 1e-13, "gtol": 1e-8})
    v = res.x if np.all(np.isfinite(res.x)) else x0
    return np.asarray(v[2:], dtype=float)


def predict(history, current):
    n = int(np.asarray(current["deal_id"]).shape[0])
    loss = np.asarray(history["loss"], dtype=float)
    known = np.isfinite(loss)
    y = loss[known]
    try:
        Xh, slopes, bounds = _raw_features(history)
        Xc, _, _ = _raw_features(current)
        Zh, Zc, sd = _standardise(Xh, Xc)
        m = slopes * sd                       # prior centre: note slope after its haircut, per SD
        if CFG.get("equal_weight"):
            m = m / float(np.sum(np.abs(m) > 0) or 1)
        Zk = Zh[known]
        if CFG["mode"] == "fixed" or y.shape[0] == 0:
            b = m
            a = _intercept(Zk @ b, y)
        else:
            if CFG.get("clamp"):
                # the box: zero to the note at face value, or zero to the note after its haircut
                edge = (slopes if CFG["clamp"] == "haircut" else bounds) * sd
                lo = np.minimum(0.0, edge)
                hi = np.maximum(0.0, edge)
            else:
                lo = np.full(m.shape, -np.inf)
                hi = np.full(m.shape, np.inf)
            if CFG["mode"] == "latent":
                mult = np.asarray(history["multiple"], dtype=float)[known]
                ok = np.isfinite(mult)
                lm = np.log(np.clip(np.where(ok, mult, 1.0), 0.02, 100.0))
                b = _latent_fit(Zk[ok], lm[ok], m, float(CFG["prior_sd"]), lo, hi) if ok.sum() >= 5 else np.clip(m, lo, hi)
                a = _intercept(Zk @ b, y)
            else:
                a, b = _map_fit(Zk, y, m, float(CFG["prior_sd"]), lo, hi)
        p = _sigmoid(a + Zc @ b)
        if CFG.get("level_only"):
            # red-team control: every deal of the quarter gets the quarter's mean probability
            p = np.full(n, float(np.mean(p)))
        if CFG.get("shuffle"):
            # red-team control: the same probabilities dealt at random among the quarter's deals
            rng = np.random.default_rng(1000 + int(np.asarray(current["period"])[0]))
            p = p[rng.permutation(n)]
    except Exception:
        _FALLBACKS[0] += 1
        p = np.full(n, float(y.mean()) if y.shape[0] else 0.5)
    rate = float(y.mean()) if y.shape[0] else 0.5
    p = np.where(np.isfinite(p), p, rate)
    return np.clip(p, 0.01, 0.99)
