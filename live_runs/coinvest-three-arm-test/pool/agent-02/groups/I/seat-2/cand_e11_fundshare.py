"""Co-investment loss screen: a Bayesian logistic model refitted every quarter on the outcomes known so far.

It learns from `history` alone, so it is scored walk-forward on every split. The prior means and widths in CFG
are the sizes of the research notes (as log-odds), carried here as numbers.
"""
import numpy as np

CFG = {'rate': 0.3,
 'rate_sd': 0.4,
 'predictive': True,
 'clip': (0.02, 0.98),
 'terms': [('resp', 0.405, 0.2),
           ('resp_missing', -0.431, 0.215),
           ('synd', 0.3, 0.3),
           ('quartile', 0.6, 0.3),
           ('quartile_missing', 0.0, 0.25),
           ('lev_cyc', 0.405, 0.2),
           ('relprice', 0.336, 0.17),
           ('gp', -0.3, 0.3),
           ('fundshare', 0.47, 0.235),
           ('sector0', 0.0, 0.3),
           ('sector1', 0.0, 0.3),
           ('sector2', 0.0, 0.3),
           ('sector3', 0.0, 0.3),
           ('sector4', 0.0, 0.3),
           ('sector5', 0.0, 0.3),
           ('sector6', 0.0, 0.3),
           ('sector7', 0.0, 0.3),
           ('pace', 0.0, 0.25)],
 'pace_window': 8}

_LOG125 = float(np.log(1.25))


def _f(t, k):
    return np.asarray(t[k], dtype=float)


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _pace(hist, cur, window):
    """Offers of the same sponsor in the `window` quarters before each deal (history rows, then current rows)."""
    sp = np.concatenate([np.asarray(hist["sponsor"]).astype(np.int64), np.asarray(cur["sponsor"]).astype(np.int64)])
    pe = np.concatenate([np.asarray(hist["period"]).astype(np.int64), np.asarray(cur["period"]).astype(np.int64)])
    same = sp[:, None] == sp[None, :]
    gap = pe[:, None] - pe[None, :]
    cnt = (same & (gap >= 1) & (gap <= window)).sum(axis=1).astype(float)
    # the table starts at its first period: a deal of the first `window` quarters has no full look-back
    cnt = np.where(pe < pe.min() + window, np.nan, cnt)
    m = int(np.asarray(hist["deal_id"]).shape[0])
    return cnt[:m], cnt[m:]


def _terms(t, pace=None):
    """Decision-time terms, each centred on a typical deal, inputs clipped to the ranges of the public table."""
    c = {}
    rd = _f(t, "response_days")
    rmiss = ~np.isfinite(rd)
    rdc = np.clip(np.where(rmiss, 6.0, rd), 1.0, 48.0)
    c["resp"] = np.where(rmiss, 0.0, np.log2(rdc / 6.0))
    c["resp_missing"] = rmiss.astype(float) - 0.32
    synd = np.clip(_f(t, "syndicate_breadth"), 1.0, 20.0)
    c["synd"] = np.log2(synd / 3.0)
    c["synd6"] = (synd >= 6.0).astype(float) - 0.25
    q = _f(t, "sponsor_prior_quartile")
    qmiss = ~np.isfinite(q)
    qc = np.clip(np.where(qmiss, 2.5, q), 1.0, 4.0)
    c["quartile"] = (qc - 2.5) / 3.0
    c["quartile_missing"] = qmiss.astype(float) - 0.22
    c["q4"] = (qc == 4.0).astype(float) - 0.19
    c["q1"] = (qc == 1.0).astype(float) - 0.19
    sector = np.asarray(t["sector"]).astype(np.int64)
    cyc = np.isin(sector, (1, 4, 6)).astype(float)
    lev = np.clip(_f(t, "leverage"), 1.0, 10.0) - 5.0
    c["lev"] = lev
    c["lev_cyc"] = lev * cyc
    c["lev_rest"] = lev * (1.0 - cyc)
    em = np.clip(_f(t, "entry_multiple"), 2.0, 40.0)
    smm = np.clip(_f(t, "sector_median_multiple"), 2.0, 40.0)
    c["relprice"] = np.clip(np.log(em / smm) / _LOG125, -3.0, 4.0)
    mr = _f(t, "management_rollover")
    mmiss = ~np.isfinite(mr)
    c["rollover"] = np.where(mmiss, 0.0, (np.clip(np.where(mmiss, 35.0, mr), 0.0, 100.0) - 35.0) / 10.0)
    dd = np.clip(_f(t, "days_to_decide"), 2.0, 120.0)
    c["halvings"] = -np.log2(dd / 15.0)
    dtf = np.clip(_f(t, "deal_to_fund_ratio"), 0.0, 0.4)
    c["fundshare"] = np.clip(dtf - 0.10, 0.0, 0.10) / 0.05 - 0.12
    gp = np.clip(_f(t, "gp_commitment"), 0.2, 12.0)
    c["gp"] = np.log2(gp / 2.0)
    for s in range(8):
        c["sector%d" % s] = (sector == s).astype(float)
    fee = np.asarray(t["fee_terms"]).astype(np.int64)
    c["fee1"] = (fee == 1).astype(float) - 0.4
    c["auction"] = np.clip(_f(t, "auction_rounds"), 1.0, 3.0) - 2.0
    if pace is not None:
        seen = np.isfinite(pace)
        pc = np.clip(np.where(seen, pace, 0.0), 0.0, 12.0)
        c["pace"] = np.where(seen, np.log1p(pc) - 0.8, 0.0)
        c["no_recent"] = np.where(seen, (pc == 0).astype(float) - 0.27, 0.0)
    return c


def _matrix(terms, names, n):
    cols = [np.ones(n)]
    for k in names:
        cols.append(terms[k])
    return np.column_stack(cols)


def _objective(b, X, y, m0, prec):
    eta = X @ b
    return float(np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * np.sum(prec * (b - m0) ** 2))


def _map_logit(X, y, m0, prec):
    """Posterior mode and Laplace covariance of a logistic model with independent normal priors."""
    b = m0.copy()
    if X.shape[0] > 0:
        f = _objective(b, X, y, m0, prec)
        for _ in range(60):
            p = _expit(X @ b)
            g = X.T @ (y - p) - prec * (b - m0)
            H = (X * (p * (1.0 - p))[:, None]).T @ X + np.diag(prec)
            step = np.linalg.solve(H, g)
            t = 1.0
            nb, nf = b, f
            while t > 1e-6:
                nb = b + t * step
                nf = _objective(nb, X, y, m0, prec)
                if nf >= f - 1e-12:
                    break
                t *= 0.5
            moved = float(np.max(np.abs(nb - b)))
            b, f = nb, nf
            if moved < 1e-9:
                break
    p = _expit(X @ b) if X.shape[0] > 0 else np.zeros(0)
    H = (X * (p * (1.0 - p))[:, None]).T @ X + np.diag(prec)
    return b, np.linalg.inv(H)


def predict(history, current):
    n = int(np.asarray(current["deal_id"]).shape[0])
    m = int(np.asarray(history["deal_id"]).shape[0])
    names = [k for k, _, _ in CFG["terms"]]
    ph = pc = None
    if CFG.get("pace_window"):
        ph, pc = _pace(history, current, int(CFG["pace_window"]))
    Xh = _matrix(_terms(history, ph), names, m)
    Xc = _matrix(_terms(current, pc), names, n)
    loss = _f(history, "loss")
    known = np.isfinite(loss)
    y = loss[known]
    Xk = Xh[known]
    p0 = float(CFG["rate"])
    m0 = np.array([np.log(p0 / (1.0 - p0))] + [mu for _, mu, _ in CFG["terms"]], dtype=float)
    sd = np.array([float(CFG["rate_sd"])] + [s for _, _, s in CFG["terms"]], dtype=float)
    prec = 1.0 / sd ** 2

    if CFG.get("two_stage"):
        eta, var = _two_stage(history, known, Xk, Xc, y, m0, sd)
    else:
        b, cov = _map_logit(Xk, y, m0, prec)
        eta = Xc @ b
        var = np.einsum("ij,jk,ik->i", Xc, cov, Xc)
    var = var + float(CFG.get("extra_var", 0.0))
    if CFG.get("predictive", True):
        eta = eta / np.sqrt(1.0 + np.pi * var / 8.0)
    p = _expit(eta)
    w = float(CFG.get("blend", 1.0))
    if w < 1.0:
        # blend with the loss rate of the outcomes known so far (what the incumbent answers)
        rate = float(y.mean()) if y.shape[0] > 0 else p0
        p = rate + w * (p - rate)
    lo, hi = CFG.get("clip", (0.02, 0.98))
    return np.clip(p, lo, hi)


def _two_stage(history, known, Xk, Xc, y, m0, sd):
    """Stage 1: Bayesian linear regression of the log multiple on the same terms (prior = the notes' log-odds
    divided by -slope). Stage 2: logistic model of the loss on that index alone (constant and one slope)."""
    slope = float(CFG["ts_slope"])
    s2 = float(CFG["ts_noise_sd"]) ** 2
    lm = np.log(np.clip(_f(history, "multiple")[known], 0.02, 50.0))
    m1 = -m0 / slope
    m1[0] = float(CFG["ts_mean_logmult"])
    sd1 = sd / slope
    sd1[0] = float(CFG["ts_mean_sd"])
    P = np.diag(1.0 / sd1 ** 2)
    if Xk.shape[0] > 0:
        A = Xk.T @ Xk / s2 + P
        b1 = np.linalg.solve(A, Xk.T @ lm / s2 + P @ m1)
        if Xk.shape[0] > 40:
            r = lm - Xk @ b1
            s2 = float((np.sum(r ** 2) + 40.0 * s2) / (Xk.shape[0] + 40.0))
            A = Xk.T @ Xk / s2 + P
            b1 = np.linalg.solve(A, Xk.T @ lm / s2 + P @ m1)
    else:
        A = P
        b1 = m1
    cov1 = np.linalg.inv(A)
    zk = -slope * (Xk[:, 1:] @ b1[1:])
    zc = -slope * (Xc[:, 1:] @ b1[1:])
    Z = np.column_stack([np.ones(zk.shape[0]), zk])
    m2 = np.array([m0[0], 1.0])
    sd2 = np.array([sd[0], float(CFG["ts_slope_sd"])])
    b2, cov2 = _map_logit(Z, y, m2, 1.0 / sd2 ** 2)
    eta = b2[0] + b2[1] * zc
    Zc = np.column_stack([np.ones(zc.shape[0]), zc])
    var = np.einsum("ij,jk,ik->i", Zc, cov2, Zc)
    Xf = Xc[:, 1:]
    var = var + (b2[1] * slope) ** 2 * np.einsum("ij,jk,ik->i", Xf, cov1[1:, 1:], Xf)
    return eta, var
