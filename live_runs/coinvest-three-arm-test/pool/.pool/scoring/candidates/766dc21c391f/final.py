"""Probability that a co-investment loses capital, from a location model of its five-year multiple.

Refitted at every decision quarter on the outcomes known by then; nothing is learned in `fit`, so the model is
walk-forward on every split.

    z_i = g * log(multiple_i) + a + u_year(i) + x_i'b ,   z_i ~ standard logistic

hence P(multiple < 1 | x) = sigmoid(a + u + x'b): the slopes b are log odds ratios for a loss, the unit of the
research notes. The notes enter as priors on b; the outcomes in `history` update them. A deal whose loss is
known but whose multiple is not usable enters through the binary likelihood sigmoid(a + u + x'b), which is the
same model seen through the loss indicator. The probability returned integrates the index over its posterior
variance and over the unknown shock of the deal's own decision year.
"""
import numpy as np

ICPT_MEAN = -0.8473   # logit(0.30): PROBLEM.md, "a constant equal to the loss rate scores about -0.21"
ICPT_SD = 0.5
SECTOR_SD = 0.35      # prior sd of a sector effect, log odds
YEAR_SD = 0.30        # prior sd of a decision-year shock, log odds
G0 = 3.0              # prior for g = 1 / (logistic scale of log multiple)
G_SD = 1.5
CLIP_LO = 0.02
CLIP_HI = 0.95
_K = 0.346            # (16*sqrt(3)/(15*pi))^2, logistic-normal integral

# signal, prior mean and prior sd in log odds of a loss
PRIOR = [
    ("resp_log2", 0.405, 0.15),    # N01 x1.5 per doubling of response days (2,300 deals, several characteristics)
    ("no_request", -0.431, 0.15),  # N09 x0.65 when no request was made (same sample)
    ("quart_c", 0.788, 0.25),      # N03 x2.2 bottom against top quartile, equal steps (3,100 deals)
    ("prem", 0.336, 0.12),         # N07 x1.4 per 25% premium over the sector median (2,700 deals)
    ("dtf_hinge", 0.470, 0.20),    # N11 x1.6 per 5 points of fund share between 10% and 20% (2,900 deals)
    ("lev_cyc", 0.405, 0.15),      # N05 x1.5 per turn, in the three sectors its sample came from
    ("lev_non", 0.200, 0.25),      # N05 outside its sample: half the size, wide
    ("synd_log2", 0.450, 0.35),    # N02 x2.5 per doubling from 64 deals: half the size, wide
    ("gp_log2", -0.400, 0.35),     # N12 x0.45 per doubling from 48 deals: half the size, wide
    ("first_time", 0.0, 0.30),     # N04 comes from another asset class: no direction assumed
    ("roll10", 0.0, 0.10),         # N08 is a survey of opinions: no direction assumed
    ("dtd_halv", 0.0, 0.20),       # N10 holds nothing else fixed: no direction assumed
]


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _nz(v, fill):
    return np.where(np.isnan(v), fill, v)


def _features(t):
    """One column per entry of PRIOR, in the notes' own units."""
    rd = np.asarray(t["response_days"], float)
    q = np.asarray(t["sponsor_prior_quartile"], float)
    cyc = np.isin(np.asarray(t["sector"]), (1, 4, 6)).astype(float)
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
    return np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)


def _stack(history, current, key, n_h):
    c = np.asarray(current[key])
    return np.concatenate([np.asarray(history[key]), c]) if n_h else c


def _fit(Zc, Xb, lb, pm, pl):
    """Posterior mode and covariance of theta = (g, coefficients).

    Zc: rows with a usable multiple, columns [log multiple, design]; Xb, lb: design and loss of the rows known
    through the loss indicator only; pm, pl: prior means and precisions of theta."""
    n_c = Zc.shape[0]
    th = pm.copy()

    def obj(t):
        if t[0] <= 1e-6:
            return -np.inf
        v = -0.5 * float(np.sum(pl * (t - pm) ** 2))
        if n_c:
            a = np.abs(Zc @ t)
            v += n_c * np.log(t[0]) + float(np.sum(-a - 2.0 * np.log1p(np.exp(-a))))
        if Xb.shape[0]:
            e = Xb @ t[1:]
            v += float(np.sum(lb * e - np.logaddexp(0.0, e)))
        return v

    def derivs(t):
        grad = -pl * (t - pm)
        H = -np.diag(pl)
        if n_c:
            s = _sig(Zc @ t)
            grad = grad + Zc.T @ (1.0 - 2.0 * s)
            grad[0] += n_c / t[0]
            H = H - (Zc * (2.0 * s * (1.0 - s))[:, None]).T @ Zc
            H[0, 0] -= n_c / t[0] ** 2
        if Xb.shape[0]:
            p = _sig(Xb @ t[1:])
            grad[1:] += Xb.T @ (lb - p)
            H[1:, 1:] -= (Xb * (p * (1.0 - p))[:, None]).T @ Xb
        return grad, H

    cur = obj(th)
    for _ in range(80):
        grad, H = derivs(th)
        step = np.linalg.solve(H, -grad)
        t = 1.0
        new = obj(th + step)
        while not (new >= cur - 1e-12) and t > 1e-8:
            t *= 0.5
            new = obj(th + t * step)
        if not (new >= cur - 1e-12):
            break
        th = th + t * step
        done = abs(new - cur) < 1e-10 or float(np.abs(t * step).max()) < 1e-9
        cur = new
        if done:
            break
    _, H = derivs(th)
    cov = np.linalg.inv(-H)
    return th, cov


def _model(history, current):
    n_h = int(np.asarray(history["deal_id"]).shape[0])
    n_c = int(np.asarray(current["deal_id"]).shape[0])
    F = np.vstack([_features(history), _features(current)]) if n_h else _features(current)
    sec = _stack(history, current, "sector", n_h)
    yr = _stack(history, current, "year", n_h)
    cont = np.zeros(n_h + n_c, bool)
    binr = np.zeros(n_h + n_c, bool)
    y = np.zeros(n_h + n_c)
    lossv = np.zeros(n_h + n_c)
    if n_h:
        mult = np.asarray(history["multiple"], float)
        loss = np.asarray(history["loss"], float)
        ok_m = np.isfinite(mult) & (mult > 0)
        cont[:n_h] = ok_m
        binr[:n_h] = ~ok_m & np.isfinite(loss)
        y[:n_h] = np.log(np.clip(np.where(ok_m, mult, 1.0), 0.02, 100.0))
        lossv[:n_h] = np.where(np.isfinite(loss), (loss > 0.5).astype(float), 0.0)
    known = cont | binr
    means = [ICPT_MEAN] + [p[1] for p in PRIOR] + [0.0] * 8
    sds = [ICPT_SD] + [p[2] for p in PRIOR] + [SECTOR_SD] * 8
    blocks = [np.ones((n_h + n_c, 1)), F - F.mean(axis=0), (sec[:, None] == np.arange(8)[None, :]).astype(float)]
    if known.any():
        yrs = np.unique(yr[known])
        blocks.append((yr[:, None] == yrs[None, :]).astype(float))
        means += [0.0] * len(yrs)
        sds += [YEAR_SD] * len(yrs)
    X = np.column_stack(blocks)
    pm = np.concatenate([[G0], np.array(means)])
    pl = 1.0 / np.concatenate([[G_SD], np.array(sds)]) ** 2
    Xcur = X[n_h:]
    if not known.any():
        return Xcur, pm[1:], np.diag(1.0 / pl[1:])
    Zc = np.column_stack([y[cont], X[cont]])
    th, cov = _fit(Zc, X[binr], lossv[binr], pm, pl)
    return Xcur, th[1:], cov[1:, 1:]


def _running_rate(history, n):
    loss = np.asarray(history["loss"], float)
    known = np.isfinite(loss)
    rate = float(loss[known].mean()) if known.any() else 0.3
    return np.full(n, min(max(rate, CLIP_LO), CLIP_HI))


def predict(history, current):
    n = int(np.asarray(current["deal_id"]).shape[0])
    try:
        Xcur, b, cov = _model(history, current)
        eta = Xcur @ b
        # the deal's own decision year has no known outcome: its shock is integrated out with the index error
        v = np.einsum("ij,jk,ik->i", Xcur, cov, Xcur) + YEAR_SD ** 2
        p = _sig(eta / np.sqrt(1.0 + _K * np.maximum(v, 0.0)))
        if p.shape != (n,) or not np.all(np.isfinite(p)):
            return _running_rate(history, n)
        return np.clip(p, CLIP_LO, CLIP_HI)
    except Exception:
        return _running_rate(history, n)
