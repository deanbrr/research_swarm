"""Co-investment loss probability: note priors updated walk-forward from the outcomes known so far.

Learns from `history` alone (no fit), so it is scored walk-forward on every split.
Each term has a prior mean and sd on the log-odds scale; the mean carries a research note where one applies.
family "LG": MAP logistic regression on the loss flag.
family "LM": Bayesian linear regression on log(multiple), turned into P(multiple < 1) with a logistic link.
family "AVG": mean of the two log-odds.
"""
import math

import numpy as np

CFG = {'family': 'AVG',
 'terms': ['resp',
           'no_request',
           'breadth',
           'quartile',
           'first_time',
           'lev_n05',
           'lev_other',
           'premium',
           'dfr_excess',
           'gp',
           'sector0',
           'sector1',
           'sector2',
           'sector3',
           'sector4',
           'sector5',
           'sector6',
           'sector7'],
 'prior': {'resp': (0.405, 0.15),
           'no_request': (-0.431, 0.15),
           'breadth': (0.3, 0.3),
           'quartile': (0.263, 0.1),
           'first_time': (0.0, 0.3),
           'lev_n05': (0.405, 0.15),
           'lev_other': (0.2, 0.2),
           'premium': (0.336, 0.1),
           'dfr_excess': (0.47, 0.15),
           'gp': (-0.2, 0.3),
           'sector0': (0.0, 0.3),
           'sector1': (0.0, 0.3),
           'sector2': (0.0, 0.3),
           'sector3': (0.0, 0.3),
           'sector4': (0.0, 0.3),
           'sector5': (0.0, 0.3),
           'sector6': (0.0, 0.3),
           'sector7': (0.0, 0.3)},
 'base_rate': 0.3,
 'base_sd': 0.5,
 's0': 0.36,
 's_n0': 10.0,
 'predictive': True,
 'clip': 0.01}

_SQ3PI = math.sqrt(3.0) / math.pi


def _z0(x):
    return np.where(np.isnan(x), 0.0, x)


def _terms(t):
    """All decision-time terms, one array per name."""
    rd = np.asarray(t["response_days"], dtype=float)
    q = np.asarray(t["sponsor_prior_quartile"], dtype=float)
    ro = np.asarray(t["management_rollover"], dtype=float)
    sec = np.asarray(t["sector"])
    lev = np.asarray(t["leverage"], dtype=float) - 5.0
    in_s = np.isin(sec, [1, 4, 6])
    out = {}
    out["resp"] = _z0(np.log2(np.maximum(rd, 0.5) / 6.0))
    out["no_request"] = np.isnan(rd).astype(float)
    out["breadth"] = np.log2(np.maximum(np.asarray(t["syndicate_breadth"], dtype=float), 1.0) / 2.0)
    out["quartile"] = np.where(np.isnan(q), 1.5, q - 1.0)
    out["first_time"] = np.isnan(q).astype(float)
    out["leverage"] = lev
    out["lev_n05"] = lev * in_s
    out["lev_other"] = lev * (~in_s)
    em = np.maximum(np.asarray(t["entry_multiple"], dtype=float), 1e-6)
    sm = np.maximum(np.asarray(t["sector_median_multiple"], dtype=float), 1e-6)
    out["premium"] = np.clip(np.log(em / sm) / math.log(1.25), -8.0, 8.0)
    out["rollover"] = _z0((ro - 34.0) / 10.0)
    out["rollover_missing"] = np.isnan(ro).astype(float)
    out["window"] = -np.log2(np.maximum(np.asarray(t["days_to_decide"], dtype=float), 1.0) / 15.0)
    out["dfr_excess"] = np.clip((np.asarray(t["deal_to_fund_ratio"], dtype=float) - 0.10) / 0.05, 0.0, 2.0)
    out["gp"] = np.log2(np.maximum(np.asarray(t["gp_commitment"], dtype=float), 0.05) / 2.0)
    out["growth_missing"] = np.isnan(np.asarray(t["revenue_growth"], dtype=float)).astype(float)
    out["margin_missing"] = np.isnan(np.asarray(t["ebitda_margin"], dtype=float)).astype(float)
    out["conc_missing"] = np.isnan(np.asarray(t["customer_concentration"], dtype=float)).astype(float)
    out["tenure_missing"] = np.isnan(np.asarray(t["ceo_tenure"], dtype=float)).astype(float)
    out["fee_terms"] = np.asarray(t["fee_terms"], dtype=float) - 1.0
    out["site_visits"] = np.minimum(np.asarray(t["site_visits"], dtype=float), 4.0) - 1.0
    out["board_seats"] = np.asarray(t["board_seats"], dtype=float) - 1.0
    out["data_room"] = np.log2(np.maximum(np.asarray(t["data_room_size"], dtype=float), 1.0) / 630.0)
    out["deck_pages"] = (np.asarray(t["deck_pages"], dtype=float) - 63.0) / 20.0
    out["auction_rounds"] = np.asarray(t["auction_rounds"], dtype=float) - 2.0
    for s in range(8):
        out["sector%d" % s] = (sec == s).astype(float)
    return out


def _design(t, names):
    f = _terms(t)
    n = np.asarray(t["deal_id"]).shape[0]
    if not names:
        return np.zeros((n, 0))
    return np.column_stack([f[k] for k in names])


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _fit_logit(X, y, m, tau):
    """MAP of a logistic regression with independent Gaussian priors N(m, tau^2). Returns w and covariance."""
    prec = 1.0 / (tau * tau)
    w = m.copy()

    def obj(v):
        eta = np.clip(X @ v, -30.0, 30.0)
        return float(np.sum(y * eta - np.log1p(np.exp(eta))) - 0.5 * np.sum(prec * (v - m) ** 2))

    cur = obj(w)
    H = np.diag(prec)
    for _ in range(60):
        p = _sigmoid(X @ w)
        g = X.T @ (y - p) - prec * (w - m)
        H = (X * (p * (1.0 - p))[:, None]).T @ X + np.diag(prec)
        step = np.linalg.solve(H, g)
        scale = 1.0
        for _ in range(30):
            cand = w + scale * step
            val = obj(cand)
            if val >= cur - 1e-12:
                break
            scale *= 0.5
        w = cand
        done = abs(val - cur) < 1e-11
        cur = val
        if done:
            break
    p = _sigmoid(X @ w)
    H = (X * (p * (1.0 - p))[:, None]).T @ X + np.diag(prec)
    return w, np.linalg.inv(H)


def _fit_linear(X, t, m, tau, sd0, n0):
    """Posterior mean of a linear regression with Gaussian priors; noise sd shrunk toward sd0."""
    prec = 1.0 / (tau * tau)
    s2 = sd0 * sd0
    n = X.shape[0]
    beta = m.copy()
    A = np.diag(prec)
    for _ in range(25):
        A = X.T @ X / s2 + np.diag(prec)
        beta = np.linalg.solve(A, X.T @ t / s2 + prec * m)
        r = t - X @ beta
        new = (n0 * sd0 * sd0 + float(r @ r)) / (n0 + n)
        if abs(new - s2) < 1e-12:
            s2 = new
            break
        s2 = new
    A = X.T @ X / s2 + np.diag(prec)
    return beta, np.linalg.inv(A), s2


def predict(history, current):
    names = list(CFG["terms"])
    n_cur = np.asarray(current["deal_id"]).shape[0]
    Xh = _design(history, names)
    Xc = _design(current, names)
    allx = np.vstack([Xh, Xc])
    allx = np.where(np.isfinite(allx), allx, np.nan)
    ok = ~np.isnan(allx)
    cnt = ok.sum(axis=0)
    centre = np.where(cnt > 0, np.where(ok, allx, 0.0).sum(axis=0) / np.maximum(cnt, 1), 0.0)
    # a value that is unexpectedly not finite is put at the centre (no information), never passed on
    Xh = np.where(np.isfinite(Xh), Xh, centre)
    Xc = np.where(np.isfinite(Xc), Xc, centre)
    is_sector = np.array([k.startswith("sector") for k in names], dtype=bool)
    centre = np.where(is_sector, 0.0, centre)
    Xh = Xh - centre
    Xc = Xc - centre

    loss = np.asarray(history["loss"], dtype=float)
    known = ~np.isnan(loss)
    y = loss[known]
    Xk = np.column_stack([np.ones(int(known.sum())), Xh[known]])
    Xp = np.column_stack([np.ones(n_cur), Xc])

    pm = np.array([CFG["prior"][k][0] for k in names], dtype=float)
    ps = np.array([CFG["prior"][k][1] for k in names], dtype=float)
    base = math.log(CFG["base_rate"] / (1.0 - CFG["base_rate"]))
    m = np.concatenate([[base], pm])
    tau = np.concatenate([[CFG["base_sd"]], ps])

    etas = []
    fam = CFG["family"]
    if fam in ("LG", "AVG"):
        w, cov = _fit_logit(Xk, y, m, tau)
        eta = Xp @ w
        if CFG.get("predictive", True):
            v = np.einsum("ij,jk,ik->i", Xp, cov, Xp)
            eta = eta / np.sqrt(1.0 + math.pi * v / 8.0)
        etas.append(eta)
    if fam in ("LM", "AVG"):
        s0 = CFG["s0"]
        mult = np.asarray(history["multiple"], dtype=float)[known]
        mult = np.where(np.isfinite(mult), mult, 1.0)
        t = np.log(np.clip(mult, 0.01, 1000.0))
        m_l = -s0 * m
        tau_l = s0 * tau
        beta, cov, s2 = _fit_linear(Xk, t, m_l, tau_l, s0 / _SQ3PI, CFG["s_n0"])
        mu = Xp @ beta
        v = np.einsum("ij,jk,ik->i", Xp, cov, Xp) if CFG.get("predictive", True) else 0.0
        s = np.sqrt(s2 + v) * _SQ3PI
        etas.append(-mu / s)
    eta = np.mean(np.vstack(etas), axis=0)
    p = _sigmoid(eta)
    lo = CFG.get("clip", 0.01)
    fallback = float(y.mean()) if y.size else CFG["base_rate"]
    p = np.where(np.isfinite(p), p, fallback)
    return np.clip(p, lo, 1.0 - lo)
