"""Seat I.7 finalist: research notes as priors, history as data, departures damped by the reliability slope.

Forecast for a deal:   p = r + a * d

  r  the incumbent's reference ("climatology"): the loss rate among the outcomes known so far.
  d  a centred departure from r. A logistic model of the cues the research notes name, each coded
     the way its note states it. Every coefficient starts at the note's log-odds and is updated on
     the outcomes known in `history`; the weight of a note's prior is the information of
     min(note sample, cap) deals, the cap set by how far the note's sample resembles this deal flow
     (never by outcomes). The two notes from samples under 100 deals enter at half their claim
     (screened results). The intercept is reset so that the mean forecast over the deals of the
     last eight quarters equals r: departures sum to about zero, the level stays the incumbent's.
  a  the damping factor. Brier gain over r is resolution minus reliability, greatest when the
     issued amplitude equals the slope b of (loss - r) on d in deals not used for fitting. b is
     estimated inside the known history by leaving one decision year out at a time, shrunk toward
     1 with the weight of 100 deals, capped at 1, and issued at 0.9 of the estimate (an amplitude a
     little below b costs almost nothing in score and steadies the yearly gains).

Nothing is fitted in `fit`: every number is learned from `history` at the call, so the forecast is
walk-forward on every split. N06 (add-ons) is recorded after the decision and is not used.
"""
import numpy as np

CAP = {"a": 400.0, "b": 100.0, "c": 40.0}  # information of a note, in deals, by relevance class
SMALL_SAMPLE_DISCOUNT = 0.5   # notes from fewer than 100 deals: half the claimed log-odds
A0, A_PRIOR_N, A_MAX, A_SCALE = 1.0, 100.0, 1.0, 0.9
WINDOW = 8                    # quarters over which departures are centred (current one included)
SPONSOR_TAU = 0.0             # > 0: sponsor effect on the log-odds, prior N(0, tau^2), one empirical-Bayes step
UNC = 0.21                    # p(1-p) at the base rate: information one deal carries about a log-odds

_LN = np.log
# cue, the note's log-odds per unit of the cue, the note's sample size, relevance class
NOTES = (
    ("N01 log2(response days / 6)",            _LN(1.5),        2300.0, "a"),
    ("N09 no request for information",         _LN(0.65),       2300.0, "a"),
    ("N03 prior-fund quartile, per step",      _LN(2.2) / 3.0,  3100.0, "a"),
    ("N04 first-time sponsor",                 _LN(0.7),         410.0, "c"),
    ("N05 leverage, the note's sectors",       _LN(1.5),         880.0, "a"),
    ("N05 leverage, other sectors",            0.0,              880.0, "b"),
    ("N07 log entry premium / log 1.25",       _LN(1.4),        2700.0, "a"),
    ("N08 management rollover / 10",           _LN(0.8),         520.0, "c"),
    ("N10 halvings of the decision window",    _LN(1.4),        1150.0, "b"),
    ("N11 fund share above 10%, per 5 points", _LN(1.6),        2900.0, "a"),
    ("N02 log2(syndicate breadth / 2)",        _LN(2.5),          64.0, "a"),
    ("N12 log2(GP commitment / 2)",            _LN(0.45),         48.0, "a"),
)


def _f(a):
    return np.asarray(a, dtype=float)


def _cues(t):
    rd = _f(t["response_days"]); rm = np.isnan(rd)
    q = _f(t["sponsor_prior_quartile"]); qm = np.isnan(q)
    cyc = np.isin(np.asarray(t["sector"]).astype(int), (1, 4, 6)).astype(float)
    lev = np.clip(_f(t["leverage"]) - 5.0, -4.0, 4.0)
    prem = np.log(np.maximum(_f(t["entry_multiple"]), 0.1) / np.maximum(_f(t["sector_median_multiple"]), 0.1)) / np.log(1.25)
    ro = _f(t["management_rollover"]); rom = np.isnan(ro)
    days = np.maximum(_f(t["days_to_decide"]), 1.0)
    dtf = _f(t["deal_to_fund_ratio"])
    syn = np.maximum(_f(t["syndicate_breadth"]), 1.0)
    gp = np.maximum(_f(t["gp_commitment"]), 0.05)
    cols = [
        np.where(rm, 0.0, np.clip(np.log2(np.maximum(np.where(rm, 6.0, rd), 0.5) / 6.0), -3.5, 3.5)),
        rm.astype(float),
        np.where(qm, 0.0, np.where(qm, 2.5, q) - 2.5),
        qm.astype(float),
        lev * cyc,
        lev * (1.0 - cyc),
        np.clip(prem, -3.5, 3.5),
        np.where(rom, 0.0, (np.where(rom, 35.0, ro) - 35.0) / 10.0),
        np.clip(-np.log2(days / 15.0), -3.5, 3.5),
        np.clip((dtf - 0.10) / 0.05, 0.0, 2.0),
        np.clip(np.log2(syn / 2.0), -3.5, 3.5),
        np.clip(np.log2(gp / 2.0), -3.5, 3.5),
    ]
    return np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _priors(xall):
    mu = np.array([n[1] * (SMALL_SAMPLE_DISCOUNT if n[2] < 100.0 else 1.0) for n in NOTES])
    n_eff = np.array([min(n[2], CAP[n[3]]) for n in NOTES])
    prec = UNC * n_eff * np.maximum(xall.var(axis=0), 1e-6)
    return mu, prec


def _map_fit(x, y, mu, prec):
    """MAP logistic: intercept (weak prior) + coefficients with prior N(mu, 1/prec). Returns (alpha, beta)."""
    m = x.shape[0]
    rate = (y.sum() + 0.6) / (m + 2.0)
    a_mu = float(np.log(rate / (1.0 - rate)))
    xb = np.column_stack([np.ones(m), x])
    pm = np.concatenate([[a_mu], mu])
    pp = np.concatenate([[1.0 / 1.5 ** 2], prec])
    w = pm.copy()
    for _ in range(40):
        p = _sig(xb @ w)
        g = xb.T @ (p - y) + pp * (w - pm)
        h = (xb * (p * (1.0 - p))[:, None]).T @ xb + np.diag(pp)
        step = np.linalg.solve(h, g)
        big = float(np.max(np.abs(step)))
        if big > 3.0:
            step = step * (3.0 / big)
        w = w - step
        if big < 1e-9:
            break
    return float(w[0]), w[1:]


def _fit(x, y, sp, mu, prec):
    """Cue model, then (if SPONSOR_TAU > 0) one empirical-Bayes step for sponsor intercepts."""
    alpha, beta = _map_fit(x, y, mu, prec)
    if SPONSOR_TAU <= 0.0:
        return beta, np.zeros(0, dtype=np.int64), np.zeros(0)
    p = _sig(alpha + x @ beta)
    ids, inv = np.unique(sp, return_inverse=True)
    resid = np.bincount(inv, weights=y - p, minlength=ids.size)
    v = np.bincount(inv, weights=p * (1.0 - p), minlength=ids.size)
    return beta, ids, resid / (v + 1.0 / SPONSOR_TAU ** 2)


def _lin(x, sp, model):
    beta, ids, u = model
    z = x @ beta
    if ids.size:
        pos = np.minimum(np.searchsorted(ids, sp), ids.size - 1)
        z = z + np.where(ids[pos] == sp, u[pos], 0.0)
    return z


def _centre(z_ref, target):
    """Intercept c with mean(sigmoid(c + z_ref)) = target."""
    target = min(max(float(target), 1e-4), 1.0 - 1e-4)
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.mean(_sig(mid + z_ref))) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _slope(xk, yk, spk, yeark, periodk, xall, spall, periodall, mu, prec):
    """Damping factor from leave-one-decision-year-out forecasts inside the known history."""
    years = np.unique(yeark)
    if years.size < 2:
        return A0
    num, den, cnt = 0.0, 0.0, 0
    for yy in years:
        out = yeark == yy
        tr = ~out
        if tr.sum() < 5:
            continue
        model = _fit(xk[tr], yk[tr], spk[tr], mu, prec)
        r_tr = float(yk[tr].mean())
        last = int(periodk[out].max())
        ref = (periodall > last - WINDOW) & (periodall <= last)
        c = _centre(_lin(xall[ref], spall[ref], model), r_tr)
        d = _sig(c + _lin(xk[out], spk[out], model)) - r_tr
        num += float(np.sum(d * (yk[out] - r_tr)))
        den += float(np.sum(d * d))
        cnt += int(out.sum())
    if cnt == 0 or den <= 0.0:
        return A0
    kappa = A_PRIOR_N * den / cnt
    return float(min(max((num + kappa * A0) / (den + kappa), 0.0), A_MAX))


def _forecast(history, current, r):
    loss = _f(history["loss"])
    known = ~np.isnan(loss)
    xh, xc = _cues(history), _cues(current)
    xall = np.vstack([xh, xc])
    per_all = np.concatenate([_f(history["period"]), _f(current["period"])])
    sph = np.asarray(history["sponsor"]).astype(np.int64)
    spc = np.asarray(current["sponsor"]).astype(np.int64)
    sp_all = np.concatenate([sph, spc])
    mu, prec = _priors(xall)
    yk, xk, spk = loss[known], xh[known], sph[known]
    model = _fit(xk, yk, spk, mu, prec)
    t = float(current["period"][0])
    ref = per_all > t - WINDOW
    c = _centre(_lin(xall[ref], sp_all[ref], model), r)
    d = _sig(c + _lin(xc, spc, model)) - r
    a = _slope(xk, yk, spk, _f(history["year"])[known], _f(history["period"])[known], xall, sp_all, per_all, mu, prec)
    return r + A_SCALE * a * d


def predict(history, current):
    n = current["deal_id"].shape[0]
    loss = _f(history["loss"])
    known = ~np.isnan(loss)
    r = float(loss[known].mean()) if known.any() else 0.5
    base = np.full(n, min(max(r, 0.005), 0.995))
    if not known.any():
        return base
    try:
        p = np.asarray(_forecast(history, current, r), dtype=float)
    except Exception:
        return base  # never leave a deal unanswered: fall back to the running rate
    p = np.where(np.isfinite(p), p, r)
    return np.clip(p, 0.005, 0.995)
