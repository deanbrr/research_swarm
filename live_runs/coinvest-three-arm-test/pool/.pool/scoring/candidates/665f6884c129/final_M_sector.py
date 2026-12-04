"""Probability that a co-investment loses capital. Learns from `history` only, so it is scored
walk-forward on every split.

Cues (8): no-request flag, log2(response days / 6), first-fund flag, previous-fund quartile,
log2(syndicate breadth / 2), leverage, entry multiple over sector median, log2(GP commitment / 2),
plus a shrunken effect per sector.
Absent values are coded with a 0/1 flag beside a value filled with a constant (six days, quartile 2.5);
the fills are the same in every call.
Outcome model: ridge regression on log(multiple) of the resolved deals. The probability of a loss is
the share of the smoothed residual distribution that lies below minus the fitted value, widened by
the uncertainty of the coefficients. Priors are stated on the log-odds scale (centre, sd) and
converted with the residual scale found in history. Centres come from the research notes: N09, N01,
N03, N07 as given, N02 and N12 (64 and 48 deals) halved, N05 (three sectors) halved, and 0 for the
first-fund flag (N04 comes from another population).
"""
import math

import numpy as np

_SD = 0.25
_CUES = (("f_noreq", -0.431), ("x_resp", 0.405), ("f_first", 0.0), ("x_quart", 0.263),
         ("x_synd", 0.458), ("x_lev", 0.203), ("x_prem", 0.336), ("x_gp", -0.399))
_SECTOR_SD = 0.3
_SQ3PI = math.sqrt(3.0) / math.pi


def _f(d, key):
    return np.asarray(d[key], dtype=float)


def _fill(x, value):
    x = np.array(x, dtype=float, copy=True)
    x[~np.isfinite(x)] = value
    return x


def _design(d):
    n = np.asarray(d["deal_id"]).shape[0]
    rd = _f(d, "response_days")
    q = _f(d, "sponsor_prior_quartile")
    em = np.clip(_fill(_f(d, "entry_multiple"), 11.0), 1.0, 60.0)
    sm = np.clip(_fill(_f(d, "sector_median_multiple"), 11.0), 1.0, 60.0)
    f = {
        "f_noreq": (~np.isfinite(rd)).astype(float),
        "x_resp": np.log2(np.clip(_fill(rd, 6.0), 0.5, 200.0) / 6.0),
        "f_first": (~np.isfinite(q)).astype(float),
        "x_quart": np.clip(_fill(q, 2.5), 1.0, 4.0) - 2.5,
        "x_synd": np.log2(np.clip(_fill(_f(d, "syndicate_breadth"), 2.0), 1.0, 64.0) / 2.0),
        "x_lev": np.clip(_fill(_f(d, "leverage"), 5.0), 0.0, 12.0) - 5.0,
        "x_prem": np.clip(np.log(em / sm) / math.log(1.25), -5.0, 5.0),
        "x_gp": np.log2(np.clip(_fill(_f(d, "gp_commitment"), 2.0), 0.1, 40.0) / 2.0),
    }
    cols = [np.ones(n)] + [f[name] for name, _ in _CUES]
    sec = _fill(_f(d, "sector"), -1.0)
    for s in range(8):
        cols.append((sec == s).astype(float))
    return np.stack(cols, axis=1)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _prob_multiple(Xh, lm, Xc, centre, sd):
    """centre/sd on the log-odds scale for columns 1.. ; column 0 is the intercept."""
    n, p = Xh.shape
    s = min(max(float(lm.std()), 0.25), 2.0)
    G = Xh.T @ Xh
    g = Xh.T @ lm
    b = np.zeros(p)
    cov = np.eye(p)
    dof = 1.0
    for _ in range(4):
        c = s * _SQ3PI
        mu0 = -c * centre
        prec = 1.0 / np.square(c * sd)
        mu0[0] = float(lm.mean())
        prec[0] = 1.0 / 9.0
        A = G / (s * s) + np.diag(prec) + 1e-8 * np.eye(p)
        b = np.linalg.solve(A, g / (s * s) + prec * mu0)
        cov = np.linalg.inv(A)
        dof = float(np.trace(G / (s * s) @ cov))
        r = lm - Xh @ b
        s = min(max(math.sqrt(float(np.sum(r * r)) / max(n - dof, 1.0)), 0.25), 2.0)
    r = lm - Xh @ b
    sr = max(float(r.std()), 0.1)
    h = 0.5 * sr * n ** (-0.2)
    keep = math.sqrt(max(1.0 - (h / sr) ** 2, 0.25))
    infl = min(math.sqrt(n / max(n - dof, 1.0)), 1.5)
    mu_c = Xc @ b
    v = np.einsum("ij,jk,ik->i", Xc, cov, Xc)
    width = np.sqrt(h * h + v)
    z = (-mu_c[:, None] - infl * keep * r[None, :]) / width[:, None]
    return _sigmoid(1.702 * z).mean(axis=1)


def _prob_logistic(Xh, y, Xc, centre, sd, rate):
    """Fallback when the multiples are not available: MAP logistic regression on loss, same cues."""
    p = Xh.shape[1]
    mu = centre.copy()
    mu[0] = math.log(max(rate, 0.02) / max(1.0 - rate, 0.02))
    prec = 1.0 / np.square(sd)
    prec[0] = 1.0 / 9.0
    b = mu.copy()
    H = np.eye(p)
    for _ in range(50):
        pr = _sigmoid(Xh @ b)
        grad = Xh.T @ (y - pr) - prec * (b - mu)
        H = (Xh * (pr * (1.0 - pr))[:, None]).T @ Xh + np.diag(prec) + 1e-8 * np.eye(p)
        step = np.linalg.solve(H, grad)
        big = float(np.max(np.abs(step)))
        if big > 5.0:
            step = step * (5.0 / big)
        b = b + step
        if big < 1e-9:
            break
    pr = _sigmoid(Xh @ b)
    H = (Xh * (pr * (1.0 - pr))[:, None]).T @ Xh + np.diag(prec) + 1e-8 * np.eye(p)
    cov = np.linalg.inv(H)
    v = np.einsum("ij,jk,ik->i", Xc, cov, Xc)
    return _sigmoid((Xc @ b) / np.sqrt(1.0 + math.pi * v / 8.0))


def predict(history, current):
    n_cur = np.asarray(current["deal_id"]).shape[0]
    loss = np.asarray(history["loss"], dtype=float)
    mult = np.asarray(history["multiple"], dtype=float)
    known = np.isfinite(loss)
    n_known = int(known.sum())
    if n_known == 0:
        return np.full(n_cur, 0.5)
    rate = float(loss[known].mean())
    if n_known < 8:
        return np.full(n_cur, min(max(rate, 0.02), 0.98))

    Xh = _design(history)
    Xc = _design(current)
    centre = np.array([0.0] + [c for _, c in _CUES] + [0.0] * 8)
    sd = np.array([3.0] + [_SD] * len(_CUES) + [_SECTOR_SD] * 8)

    ok = known & np.isfinite(mult)
    if int(ok.sum()) >= 8 and int(ok.sum()) >= 0.8 * n_known:
        lm = np.log(np.clip(mult[ok], 0.02, 100.0))
        p = _prob_multiple(Xh[ok], lm, Xc, centre, sd)
    else:
        p = _prob_logistic(Xh[known], loss[known], Xc, centre, sd, rate)
    p = np.where(np.isfinite(p), p, rate)
    return np.clip(p, 0.01, 0.99)
