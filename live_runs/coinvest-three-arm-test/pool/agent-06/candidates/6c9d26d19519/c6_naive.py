"""Loss probability from a location model of the five-year multiple, learned walk-forward.

Model, refitted at every decision quarter on the outcomes known by then (nothing is learned in `fit`):

    z_i = g * log(multiple_i) + a + x_i'b ,   z_i ~ standard logistic

so that P(multiple < 1 | x) = sigmoid(a + x'b): the slopes b are log odds ratios for a loss, the unit of
the research notes. The notes enter as priors on b (mean and standard deviation per signal); the outcomes in
`history` update them. The probability returned integrates over the posterior uncertainty of the index.
"""
import numpy as np

CFG = {
    "use_multiple": True,    # False: binary likelihood on `loss` only
    "prior_scale": 1.0,      # multiplies the prior sd of every slope
    "use_notes": True,       # False: every slope prior is centred on zero
    "sector_sd": 0.35,       # prior sd of a sector effect (0 = no sector effects)
    "icpt_mean": -0.8473,    # logit(0.30): PROBLEM.md says a constant near the loss rate scores about -0.21
    "icpt_sd": 0.5,
    "g0": 3.0,               # prior for g = 1 / scale of log multiple
    "g_sd": 1.5,
    "predictive": True,      # integrate the posterior uncertainty of the index
    "year_sd": 0.3,          # > 0: one random effect per decision year with known outcomes
    "extra_sd": 0.0,         # > 0: block of signals without a note, zero-mean prior of this sd
    "clip_lo": 0.02,
    "clip_hi": 0.95,
}

# signal: (prior mean, prior sd) in log odds of a loss
PRIOR = [
    ("resp_log2", 0.405, 0.063),    # N01 x1.5 per doubling of response days (2,300 deals, several characteristics)
    ("no_request", -0.431, 0.063),  # N09 x0.65 when no request was made (same sample)
    ("quart_c", 0.788, 0.054),      # N03 x2.2 bottom against top quartile, equal steps (3,100 deals)
    ("prem", 0.336, 0.058),         # N07 x1.4 per 25% premium over the sector median (2,700 deals)
    ("dtf_hinge", 0.470, 0.056),    # N11 x1.6 per 5 points of fund share between 10% and 20% (2,900 deals)
    ("lev_cyc", 0.405, 0.10),      # N05 x1.5 per turn, in the three sectors its sample came from
    ("lev_non", 0.405, 0.10),      # N05 outside its sample: half the size, wide
    ("synd_log2", 0.916, 0.375),    # N02 x2.5 per doubling from 64 deals: half the size, wide
    ("gp_log2", -0.799, 0.433),     # N12 x0.45 per doubling from 48 deals: half the size, wide
    ("first_time", -0.357, 0.148),     # N04 comes from another asset class: no direction assumed
    ("roll10", -0.223, 0.13),         # N08 is a survey of opinions: no direction assumed
    ("dtd_halv", 0.336, 0.088),       # N10 holds nothing else fixed: no direction assumed
]
NOTE_BACKED = 9  # the first nine priors carry a note's direction

_K = 0.346  # (16*sqrt(3)/(15*pi))^2, logistic-normal integral


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _nz(v, fill):
    return np.where(np.isnan(v), fill, v)


def _features(t):
    """Note-backed signals, one column per entry of PRIOR, in the notes' own units."""
    rd = np.asarray(t["response_days"], float)
    q = np.asarray(t["sponsor_prior_quartile"], float)
    sec = np.asarray(t["sector"])
    cyc = np.isin(sec, (1, 4, 6)).astype(float)
    lev = np.clip(np.asarray(t["leverage"], float) - 5.0, -4.0, 5.0)
    em = np.maximum(np.asarray(t["entry_multiple"], float), 0.5)
    sm = np.maximum(np.asarray(t["sector_median_multiple"], float), 0.5)
    mr = np.asarray(t["management_rollover"], float)
    cols = [
        np.where(np.isnan(rd), 0.0, np.clip(np.log2(np.maximum(_nz(rd, 6.0), 0.5) / 6.0), -3.0, 3.5)),
        np.isnan(rd).astype(float),
        np.where(np.isnan(q), 0.0, (np.clip(_nz(q, 2.5), 1.0, 4.0) - 2.5) / 3.0),
        np.clip(np.log(em / sm) / np.log(1.25), -4.0, 5.0),
        np.clip((np.asarray(t["deal_to_fund_ratio"], float) - 0.10) / 0.05, 0.0, 2.0),
        lev * cyc,
        lev * (1.0 - cyc),
        np.clip(np.log2(np.maximum(np.asarray(t["syndicate_breadth"], float), 1.0) / 2.0), -1.0, 4.5),
        np.clip(np.log2(np.maximum(np.asarray(t["gp_commitment"], float), 0.05) / 2.0), -4.0, 3.0),
        np.isnan(q).astype(float),
        np.where(np.isnan(mr), 0.0, (np.clip(_nz(mr, 35.0), 0.0, 100.0) - 35.0) / 10.0),
        np.clip(-np.log2(np.maximum(np.asarray(t["days_to_decide"], float), 1.0) / 15.0), -3.0, 3.0),
    ]
    return np.column_stack(cols)


def _extra(t):
    """Signals without a note, each scaled to a spread of about one."""
    rg = np.asarray(t["revenue_growth"], float)
    em = np.asarray(t["ebitda_margin"], float)
    cc = np.asarray(t["customer_concentration"], float)
    ct = np.asarray(t["ceo_tenure"], float)
    mr = np.asarray(t["management_rollover"], float)
    reg = np.asarray(t["region"])
    cols = [
        np.asarray(t["fee_terms"], float) - 1.0,
        np.asarray(t["auction_rounds"], float) - 2.0,
        np.asarray(t["advisor_tier"], float) - 2.0,
        np.clip(np.log(np.maximum(np.asarray(t["data_room_size"], float), 10.0) / 630.0) / 0.7, -4.0, 4.0),
        np.clip((np.asarray(t["deck_pages"], float) - 63.0) / 20.0, -4.0, 4.0),
        np.clip(np.asarray(t["site_visits"], float) - 1.0, -1.0, 4.0),
        np.asarray(t["board_seats"], float) - 1.0,
        np.where(np.isnan(rg), 0.0, np.clip((_nz(rg, 7.5) - 7.5) / 9.0, -4.0, 4.0)),
        np.isnan(rg).astype(float),
        np.where(np.isnan(em), 0.0, np.clip((_nz(em, 21.75) - 21.75) / 7.5, -4.0, 4.0)),
        np.isnan(em).astype(float),
        np.where(np.isnan(cc), 0.0, np.clip(np.log(np.maximum(_nz(cc, 14.0), 1.0) / 14.0) / 0.6, -4.0, 4.0)),
        np.isnan(cc).astype(float),
        np.where(np.isnan(ct), 0.0, np.clip(np.log(np.maximum(_nz(ct, 6.1), 0.05) / 6.1) / 0.8, -4.0, 4.0)),
        np.isnan(ct).astype(float),
        np.isnan(mr).astype(float),
        np.clip(np.log(np.maximum(np.asarray(t["company_age"], float), 1.0) / 22.0) / 0.7, -4.0, 4.0),
        np.clip(np.log(np.maximum(np.asarray(t["employees"], float), 5.0) / 870.0) / 1.0, -4.0, 4.0),
        (reg == 1).astype(float),
        (reg == 2).astype(float),
        np.clip((np.asarray(t["sector_median_multiple"], float) - 11.0) / 1.5, -4.0, 4.0),
    ]
    return np.column_stack(cols)


def _design(history, current):
    """Design matrices for the known-outcome rows and the current rows, with prior means and precisions.

    Column order: intercept, note signals (centred on all deals offered so far), [extra block], [sectors], [years]."""
    cfg = CFG
    n_h = history["deal_id"].shape[0]
    n_c = current["deal_id"].shape[0]
    F = np.vstack([_features(history), _features(current)]) if n_h else _features(current)
    means = [cfg["icpt_mean"]]
    sds = [cfg["icpt_sd"]]
    for k, (_, m, s) in enumerate(PRIOR):
        means.append(m if cfg["use_notes"] else 0.0)
        sds.append(s * cfg["prior_scale"])
    blocks = [np.ones((n_h + n_c, 1)), F - F.mean(axis=0)]
    if cfg["extra_sd"] > 0:
        E = np.vstack([_extra(history), _extra(current)]) if n_h else _extra(current)
        blocks.append(E - E.mean(axis=0))
        means += [0.0] * E.shape[1]
        sds += [cfg["extra_sd"] * cfg["prior_scale"]] * E.shape[1]
    sec_all = np.concatenate([np.asarray(history["sector"]), np.asarray(current["sector"])]) if n_h else np.asarray(current["sector"])
    if cfg["sector_sd"] > 0:
        blocks.append((sec_all[:, None] == np.arange(8)[None, :]).astype(float))
        means += [0.0] * 8
        sds += [cfg["sector_sd"]] * 8
    X = np.column_stack(blocks)
    loss = np.asarray(history["loss"], float) if n_h else np.zeros(0)
    known = np.zeros(n_h + n_c, bool)
    known[:n_h] = ~np.isnan(loss)
    if n_h:
        mult = np.asarray(history["multiple"], float)
        known[:n_h] &= np.isfinite(mult) & (mult > 0)
    n_shared = X.shape[1]
    if cfg["year_sd"] > 0 and known.any():
        yr_all = np.concatenate([np.asarray(history["year"]), np.asarray(current["year"])])
        yrs = np.unique(yr_all[known])
        X = np.column_stack([X, (yr_all[:, None] == yrs[None, :]).astype(float)])
        means += [0.0] * len(yrs)
        sds += [cfg["year_sd"]] * len(yrs)
    Xk = X[known]
    Xc = X[n_h:]
    yk = np.log(np.clip(mult[known[:n_h]], 0.02, 100.0)) if known.any() else np.zeros(0)
    lk = loss[known[:n_h]] if known.any() else np.zeros(0)
    return Xk, Xc, yk, lk, np.array(means), np.array(sds), n_shared


def _loglik_z(z):
    a = np.abs(z)
    return float(np.sum(-a - 2.0 * np.log1p(np.exp(-a))))


def _fit_cont(X, y, m, lam, g0, g_sd):
    """Maximise sum[log g + log logistic-density(g*y + X b)] - prior penalties; returns b and its covariance."""
    n, p = X.shape
    Z = np.column_stack([y, X])
    th = np.concatenate([[g0], m])
    pm = np.concatenate([[g0], m])
    pl = np.concatenate([[1.0 / g_sd ** 2], lam])

    def obj(t):
        if t[0] <= 1e-6:
            return -np.inf
        return n * np.log(t[0]) + _loglik_z(Z @ t) - 0.5 * float(np.sum(pl * (t - pm) ** 2))

    cur = obj(th)
    H = None
    for _ in range(60):
        s = _sig(Z @ th)
        grad = Z.T @ (1.0 - 2.0 * s) - pl * (th - pm)
        grad[0] += n / th[0]
        H = -(Z * (2.0 * s * (1.0 - s))[:, None]).T @ Z - np.diag(pl)
        H[0, 0] -= n / th[0] ** 2
        step = np.linalg.solve(H, -grad)
        t = 1.0
        new = obj(th + step)
        while not (new >= cur - 1e-12) and t > 1e-8:
            t *= 0.5
            new = obj(th + t * step)
        th = th + t * step
        done = abs(new - cur) < 1e-10 or float(np.abs(t * step).max()) < 1e-9
        cur = new
        if done:
            break
    s = _sig(Z @ th)
    H = -(Z * (2.0 * s * (1.0 - s))[:, None]).T @ Z - np.diag(pl)
    H[0, 0] -= n / th[0] ** 2
    cov = np.linalg.inv(-H)
    return th[1:], cov[1:, 1:]


def _fit_bin(X, l, m, lam):
    """Binary logistic posterior mode with the same priors."""
    th = m.copy()

    def obj(t):
        e = X @ t
        return float(np.sum(l * e - np.logaddexp(0.0, e))) - 0.5 * float(np.sum(lam * (t - m) ** 2))

    cur = obj(th)
    for _ in range(60):
        pr = _sig(X @ th)
        grad = X.T @ (l - pr) - lam * (th - m)
        H = -(X * (pr * (1.0 - pr))[:, None]).T @ X - np.diag(lam)
        step = np.linalg.solve(H, -grad)
        t = 1.0
        new = obj(th + step)
        while not (new >= cur - 1e-12) and t > 1e-8:
            t *= 0.5
            new = obj(th + t * step)
        th = th + t * step
        done = abs(new - cur) < 1e-10 or float(np.abs(t * step).max()) < 1e-9
        cur = new
        if done:
            break
    pr = _sig(X @ th)
    H = -(X * (pr * (1.0 - pr))[:, None]).T @ X - np.diag(lam)
    return th, np.linalg.inv(-H)


def predict(history, current):
    cfg = CFG
    Xk, Xc, yk, lk, m, sd, n_shared = _design(history, current)
    lam = 1.0 / sd ** 2
    if Xk.shape[0] == 0:
        b, cov = m, np.diag(sd ** 2)
    elif cfg["use_multiple"]:
        b, cov = _fit_cont(Xk, yk, m, lam, cfg["g0"], cfg["g_sd"])
    else:
        b, cov = _fit_bin(Xk, lk, m, lam)
    # current deals belong to a year without known outcomes: their year columns are zero
    eta = Xc @ b
    if cfg["predictive"]:
        v = np.einsum("ij,jk,ik->i", Xc, cov, Xc) + cfg["year_sd"] ** 2
        eta = eta / np.sqrt(1.0 + _K * np.maximum(v, 0.0))
    p = _sig(eta)
    p = np.where(np.isfinite(p), p, 0.3)
    return np.clip(p, cfg["clip_lo"], cfg["clip_hi"])
