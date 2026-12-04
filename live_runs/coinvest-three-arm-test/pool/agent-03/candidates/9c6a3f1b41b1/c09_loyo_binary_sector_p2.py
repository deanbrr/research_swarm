"""Probability that a co-investment loses capital.

A logistic model of the loss whose coefficients start from the research notes (Gaussian priors,
note value as the mean, a standard deviation that reflects how much the note's sample deserves)
and are updated on the outcomes known so far (maximum a posteriori, refitted at every call).

mode "WF":   learns from `history` only, so it is scored walk-forward on every split.
mode "LOYO": diagnostic for the dev split only. Trains on the public table without the decision
             year being scored, to measure a specification with about 530 outcomes out of sample.
"""

import numpy as np
from scipy import optimize, special

# CFG-BEGIN
CFG = {
    'mode': 'LOYO',
    'ordinal': False,
    'cuts': (0.75, 0.9, 1.0, 1.15, 1.35),
    'sector_sd': 0.3,
    'prior_scale': 1.0,
    'use_notes': True,
    'learn': True,
    'drop': (),
    'override': {'lsynd': (0.46, 0.21), 'lgp': (-0.35, 0.22)},
    'shrink_k': 0.0,
}
# CFG-END

# feature, prior mean of its log-odds coefficient, prior standard deviation
PRIORS = (
    ("lresp", 0.405, 0.15),      # N01: 1.5x odds per doubling of response days (2,300 deals)
    ("respmiss", -0.431, 0.15),  # N09: 0.65x odds when no request was made (same sample)
    ("lsynd", 0.916, 0.45),      # N02: 2.5x odds per doubling of the syndicate (64 deals)
    ("qstep", 0.263, 0.12),      # N03: 2.2x odds bottom vs top quartile, equal steps (3,100 deals)
    ("qmiss", 0.04, 0.40),       # N04: 0.7x odds vs the average established sponsor (other asset class)
    ("lev_cyc", 0.405, 0.15),    # N05: 1.5x odds per turn, in the sectors of its sample (1, 4, 6)
    ("lev_oth", 0.20, 0.25),     # N05 outside its sample
    ("prem", 1.508, 0.40),       # N07: 1.4x odds per 25% premium over the sector median
    ("dfr", 0.470, 0.20),        # N11: 1.6x odds per 5 points of fund share between 10% and 20%
    ("lgp", -0.799, 0.45),       # N12: 0.45x odds per doubling of the GP commitment (48 deals)
)
N_SECTORS = 8
BASE_LOGIT = -0.85               # a loss rate of about 0.3 (problem statement)
LATENT_SCALE = 0.35              # log-multiple units per logit, only for the prior of the cut spacing

_TRAIN = {}
_CACHE = {}


def _f(d, k):
    return np.asarray(d[k], dtype=float)


def _features(d):
    rd = _f(d, "response_days")
    rmiss = np.isnan(rd)
    lresp = np.where(rmiss, 0.0, np.log2(np.maximum(np.where(rmiss, 6.0, rd), 0.5) / 6.0))
    lsynd = np.log2(np.maximum(_f(d, "syndicate_breadth"), 1.0) / 2.0)
    q = _f(d, "sponsor_prior_quartile")
    qmiss = np.isnan(q)
    qstep = np.where(qmiss, 0.0, np.where(qmiss, 1.0, q) - 1.0)
    sec = np.asarray(d["sector"]).astype(int)
    cyc = np.isin(sec, (1, 4, 6)).astype(float)
    lev = _f(d, "leverage") - 5.0
    prem = np.log(np.maximum(_f(d, "entry_multiple"), 1e-6) / np.maximum(_f(d, "sector_median_multiple"), 1e-6))
    dfr = np.clip((_f(d, "deal_to_fund_ratio") - 0.10) / 0.05, 0.0, 2.0)
    lgp = np.log2(np.maximum(_f(d, "gp_commitment"), 0.05) / 2.0)
    named = {
        "lresp": lresp, "respmiss": rmiss.astype(float), "lsynd": lsynd, "qstep": qstep,
        "qmiss": qmiss.astype(float), "lev_cyc": lev * cyc, "lev_oth": lev * (1.0 - cyc),
        "prem": prem, "dfr": dfr, "lgp": lgp,
    }
    cols = [named[name] for name, _, _ in PRIORS if name not in CFG["drop"]]
    if CFG["sector_sd"] > 0:
        cols += [(sec == s).astype(float) for s in range(N_SECTORS)]
    X = np.column_stack(cols)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def _prior():
    mean, sd = [], []
    for name, m, s in PRIORS:
        if name in CFG["drop"]:
            continue
        if name in CFG["override"]:
            m, s = CFG["override"][name]
        mean.append(m if CFG["use_notes"] else 0.0)
        sd.append(s * CFG["prior_scale"])
    if CFG["sector_sd"] > 0:
        mean += [0.0] * N_SECTORS
        sd += [CFG["sector_sd"]] * N_SECTORS
    mean = np.array(mean)
    sd = np.array(sd)
    return mean, 1.0 / (sd * sd)


def _fit_binary(X, y, mean, prec):
    """MAP of intercept and coefficients; returns (b0, beta)."""
    n, p = X.shape
    Xa = np.column_stack([np.ones(n), X])
    m_a = np.concatenate([[BASE_LOGIT - float((X @ mean).mean()) if n else BASE_LOGIT], mean])
    p_a = np.concatenate([[1.0 / 1.5 ** 2], prec])
    b = m_a.copy()
    if not CFG["learn"]:
        p_a = np.concatenate([[1.0 / 1.5 ** 2], np.full(p, 1e9)])

    def obj(bb):
        z = Xa @ bb
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(p_a * (bb - m_a) ** 2))

    f0 = obj(b)
    for _ in range(100):
        z = Xa @ b
        pr = special.expit(z)
        g = Xa.T @ (pr - y) + p_a * (b - m_a)
        H = (Xa * (pr * (1.0 - pr))[:, None]).T @ Xa + np.diag(p_a)
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            bn = b - t * step
            fn = obj(bn)
            if fn <= f0 + 1e-12 or t < 1e-6:
                break
            t *= 0.5
        done = float(np.max(np.abs(bn - b))) < 1e-10
        b, f0 = bn, fn
        if done:
            break
    return float(b[0]), b[1:]


def _fit_ordinal(X, mult, mean, prec, cuts):
    """Cumulative logit: P(multiple < cut_k) = logistic(theta_k + x.beta). Returns (theta at cut 1.0, beta)."""
    n, p = X.shape
    cuts = np.asarray(cuts, dtype=float)
    K = len(cuts)
    cat = np.searchsorted(cuts, mult, side="right")          # 0..K ; multiple < cuts[0] -> 0
    i_loss = int(np.argmin(np.abs(cuts - 1.0)))
    gap0 = np.diff(np.log(cuts)) / LATENT_SCALE               # prior spacing of the thetas
    off = float((X @ mean).mean()) if n else 0.0
    theta0 = BASE_LOGIT - off + np.concatenate([[0.0], np.cumsum(gap0)])
    theta0 = theta0 - (theta0[i_loss] - (BASE_LOGIT - off))
    x0 = np.concatenate([[theta0[0]], np.log(gap0), mean])
    prec_b = prec if CFG["learn"] else np.full(p, 1e9)
    has_up = cat < K
    has_lo = cat > 0
    iu = np.where(has_up, cat, 0)                             # index of the upper theta
    il = np.where(has_lo, cat - 1, 0)                         # index of the lower theta

    def fun(par):
        a = par[0]
        d = par[1:K]
        beta = par[K:]
        inc = np.exp(d)
        theta = a + np.concatenate([[0.0], np.cumsum(inc)])
        eta = X @ beta
        su = np.where(has_up, special.expit(theta[iu] + eta), 1.0)
        sl = np.where(has_lo, special.expit(theta[il] + eta), 0.0)
        P = np.maximum(su - sl, 1e-12)
        du = np.where(has_up, su * (1.0 - su), 0.0) / P
        dl = np.where(has_lo, sl * (1.0 - sl), 0.0) / P
        nll = -float(np.sum(np.log(P)))
        g_eta = -(du - dl)
        g_theta = -(np.bincount(iu, weights=du * has_up, minlength=K)[:K] - np.bincount(il, weights=dl * has_lo, minlength=K)[:K])
        # priors: loss-cut theta (weak), log increments (weak), betas
        r_t = theta[i_loss] - (BASE_LOGIT - off)
        r_d = d - np.log(gap0)
        r_b = beta - mean
        nll += 0.5 * r_t * r_t / 1.5 ** 2 + 0.5 * float(np.sum(r_d * r_d)) + 0.5 * float(np.sum(prec_b * r_b * r_b))
        g_theta = g_theta.copy()
        g_theta[i_loss] += r_t / 1.5 ** 2
        g_a = float(np.sum(g_theta))
        tail = np.cumsum(g_theta[::-1])[::-1]                 # tail[k] = sum_{j>=k} g_theta[j]
        g_d = inc * tail[1:] + r_d
        g_b = X.T @ g_eta + prec_b * r_b
        return nll, np.concatenate([[g_a], g_d, g_b])

    res = optimize.minimize(fun, x0, jac=True, method="BFGS", options={"gtol": 1e-6, "maxiter": 500})
    par = res.x
    theta = par[0] + np.concatenate([[0.0], np.cumsum(np.exp(par[1:K]))])
    return float(theta[i_loss]), par[K:]


def _train_model(d, rows):
    X = _features(d)[rows]
    y = _f(d, "loss")[rows]
    mean, prec = _prior()
    if CFG["ordinal"]:
        mult = _f(d, "multiple")[rows]
        ok = np.isfinite(mult)
        if ok.all() and len(y) > 0:
            return _fit_ordinal(X, mult, mean, prec, CFG["cuts"])
    return _fit_binary(X, y, mean, prec)


def fit(train):
    if CFG["mode"] == "LOYO":
        for k in train:
            _TRAIN[k] = np.array(train[k])


def predict(history, current):
    n = np.asarray(current["deal_id"]).shape[0]
    if CFG["mode"] == "LOYO":
        year = int(np.asarray(current["year"])[0])
        if year not in _CACHE:
            loss = _f(_TRAIN, "loss")
            rows = np.isfinite(loss) & (np.asarray(_TRAIN["year"]).astype(int) != year)
            _CACHE[year] = _train_model(_TRAIN, rows)
        b0, beta = _CACHE[year]
    else:
        loss = _f(history, "loss")
        rows = np.isfinite(loss)
        b0, beta = _train_model(history, rows)
    p = special.expit(b0 + _features(current) @ beta)
    p = np.where(np.isfinite(p), p, 0.3)
    return np.clip(p, 0.01, 0.99).reshape(n)
