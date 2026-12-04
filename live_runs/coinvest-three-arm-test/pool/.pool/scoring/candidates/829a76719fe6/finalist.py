"""Co-investment loss screen: finalist of seat I.2.

A Bayesian logistic model, refitted at every decision quarter on the outcomes known by then. It learns from
`history` alone (there is no fit), so it is scored walk-forward on every split.

Terms and priors (log-odds of a loss; N.. = research note, with the size it is given here):
  N01 response time, per doubling against 6 days          +0.405 as stated
  N09 no request for information                          -0.431 as stated
  N02 syndicate breadth, per doubling                     +0.30  (stated 0.916 from 64 deals: direction only)
  N03 previous-fund quartile, bottom against top, linear  +0.60  (stated 0.788)
  N04 first-time sponsor                                   0     (stated -0.357 in another setting)
  N05 leverage per turn, sectors 1, 4, 6 only             +0.405 as stated for its own sample
  N07 entry multiple over sector median, per 25%          +0.336 as stated
  N12 GP commitment, per doubling                         -0.30  (stated -0.799 from 48 deals: direction only)
  sector effects (eight, shrunk to zero) and the sponsor's offers in the previous 8 quarters: prior mean 0.
Not used: N06 (known only after the decision), N08, N10, N11 (no support on the public table or walk-forward).
The answer is blended with the loss rate of the outcomes known so far (weight 0.85 on the model).
"""
import numpy as np

RATE = 0.30        # prior loss rate of a typical deal
RATE_SD = 0.40     # sd of that prior, on the log-odds
BLEND = 0.85       # weight of the model; the rest goes to the loss rate known so far
PACE_WINDOW = 8    # quarters of look-back for the sponsor's offers
CLIP = (0.02, 0.98)

TERMS = [
    ("resp", 0.405, 0.20),
    ("resp_missing", -0.431, 0.215),
    ("synd", 0.30, 0.30),
    ("quartile", 0.60, 0.30),
    ("quartile_missing", 0.0, 0.25),
    ("lev_cyc", 0.405, 0.20),
    ("relprice", 0.336, 0.17),
    ("gp", -0.30, 0.30),
    ("sector0", 0.0, 0.30),
    ("sector1", 0.0, 0.30),
    ("sector2", 0.0, 0.30),
    ("sector3", 0.0, 0.30),
    ("sector4", 0.0, 0.30),
    ("sector5", 0.0, 0.30),
    ("sector6", 0.0, 0.30),
    ("sector7", 0.0, 0.30),
    ("pace", 0.0, 0.25),
]

_LOG125 = float(np.log(1.25))


def _f(t, k):
    return np.asarray(t[k], dtype=float)


def _num(t, k, default):
    """A field that should never be missing; a non-finite entry falls back to the typical value."""
    x = _f(t, k)
    return np.where(np.isfinite(x), x, default)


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


def _terms(t, pace):
    """Decision-time terms, each centred on a typical deal, inputs clipped to the ranges of the public table."""
    c = {}
    rd = _f(t, "response_days")
    rmiss = ~np.isfinite(rd)
    rdc = np.clip(np.where(rmiss, 6.0, rd), 1.0, 48.0)
    c["resp"] = np.where(rmiss, 0.0, np.log2(rdc / 6.0))
    c["resp_missing"] = rmiss.astype(float) - 0.32
    synd = np.clip(_num(t, "syndicate_breadth", 3.0), 1.0, 20.0)
    c["synd"] = np.log2(synd / 3.0)
    q = _f(t, "sponsor_prior_quartile")
    qmiss = ~np.isfinite(q)
    qc = np.clip(np.where(qmiss, 2.5, q), 1.0, 4.0)
    c["quartile"] = (qc - 2.5) / 3.0
    c["quartile_missing"] = qmiss.astype(float) - 0.22
    sector = np.asarray(t["sector"]).astype(np.int64)
    cyc = np.isin(sector, (1, 4, 6)).astype(float)
    lev = np.clip(_num(t, "leverage", 5.0), 1.0, 10.0) - 5.0
    c["lev_cyc"] = lev * cyc
    em = np.clip(_num(t, "entry_multiple", 11.0), 2.0, 40.0)
    smm = np.clip(_num(t, "sector_median_multiple", 11.0), 2.0, 40.0)
    c["relprice"] = np.clip(np.log(em / smm) / _LOG125, -3.0, 4.0)
    gp = np.clip(_num(t, "gp_commitment", 2.0), 0.2, 12.0)
    c["gp"] = np.log2(gp / 2.0)
    for s in range(8):
        c["sector%d" % s] = (sector == s).astype(float)
    seen = np.isfinite(pace)
    pc = np.clip(np.where(seen, pace, 0.0), 0.0, 12.0)
    c["pace"] = np.where(seen, np.log1p(pc) - 0.8, 0.0)
    return c


def _matrix(terms, n):
    cols = [np.ones(n)]
    for k, _, _ in TERMS:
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
    ph, pc = _pace(history, current, PACE_WINDOW)
    Xh = _matrix(_terms(history, ph), m)
    Xc = _matrix(_terms(current, pc), n)
    loss = _f(history, "loss")
    known = np.isfinite(loss)
    y = loss[known]
    Xk = Xh[known]
    m0 = np.array([np.log(RATE / (1.0 - RATE))] + [mu for _, mu, _ in TERMS], dtype=float)
    sd = np.array([RATE_SD] + [s for _, _, s in TERMS], dtype=float)
    prec = 1.0 / sd ** 2

    b, cov = _map_logit(Xk, y, m0, prec)
    eta = Xc @ b
    var = np.einsum("ij,jk,ik->i", Xc, cov, Xc)
    # Laplace predictive: the uncertainty of the coefficients pulls the answer towards one half
    p = _expit(eta / np.sqrt(1.0 + np.pi * var / 8.0))
    # blend with the loss rate of the outcomes known so far (what the incumbent answers)
    rate = float(y.mean()) if y.shape[0] > 0 else RATE
    p = rate + BLEND * (p - rate)
    p = np.where(np.isfinite(p), p, rate)
    return np.clip(p, CLIP[0], CLIP[1])
