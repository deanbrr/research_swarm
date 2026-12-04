"""Seat I.7: research notes as priors, history as data, departures damped by the reliability slope.

Forecast for a deal:   p = r + a * d
  r  the incumbent's reference: loss rate among the outcomes known so far ("climatology")
  d  a centred departure from r, from a logistic model of the note-coded cues whose coefficients
     start at the research notes' odds ratios and are updated on the outcomes known in `history`
     (Gaussian prior per note, weight set by the note's sample and relevance, never by outcomes)
  a  damping factor: the slope of (loss - r) on d in deals NOT used for fitting (leave one decision
     year out inside the known history), shrunk toward A0 and capped (forecast verification:
     score gain = resolution - reliability, greatest when the issued amplitude equals that slope)

Everything is learned from `history` at each call, so the forecast is walk-forward on every split.
"""
import numpy as np

CFG = {
    "mode": "map",        # "map": notes as prior means, data update; "prior": notes at face value; "ridge0": prior mean 0
    "cues": "all",        # "all" or "A" (large-sample multivariate notes only)
    "cap_a": 400.0,       # information (in deals) granted to a same-population multivariate note
    "cap_b": 100.0,       # ... to a univariate or sub-population note
    "cap_c": 40.0,        # ... to a note from another population or without data
    "damp": "loyo",       # "loyo": slope from leave-one-year-out forecasts; "none": a = A0
    "a0": 1.0,            # prior value of the damping factor
    "a_prior_n": 100.0,   # weight of A0, in deals
    "a_max": 1.0,         # never amplify beyond the model
    "a_scale": 1.0,       # final multiplier on a (1 = score-optimal estimate)
    "window": 8,          # quarters (current one included) over which departures are centred
    "prior_scale": 1.0,   # multiplier on every note's log-odds
    "ss_discount": 1.0,   # multiplier on the log-odds of notes from samples under 100 deals (screened results)
    "sector_n": 0.0,      # > 0: sector effects with prior mean 0 and the information of this many deals
    "level_n": 0.0,       # > 0: log sector median multiple as a cue with prior mean 0 (information in deals)
    "sector_key": "sector",  # field whose levels get the sector effects (the null test swaps in a random factor)
    "sponsor_tau": 0.0,   # > 0: sponsor effects with prior N(0, tau^2) on the log-odds, for sponsors with
    "sponsor_min": 3,     #      at least this many known outcomes
}

_LN = np.log
# name, prior log-odds per unit, note sample size, relevance class
_NOTES = (
    ("N01_resp_log2",   _LN(1.5),        2300.0, "a"),
    ("N09_resp_none",   _LN(0.65),       2300.0, "a"),
    ("N03_quartile",    _LN(2.2) / 3.0,  3100.0, "a"),
    ("N04_first_time",  _LN(0.7),         410.0, "c"),
    ("N05_lev_cyc",     _LN(1.5),         880.0, "a"),
    ("N05_lev_other",   0.0,              880.0, "b"),
    ("N07_premium",     _LN(1.4),        2700.0, "a"),
    ("N08_rollover",    _LN(0.8),         520.0, "c"),
    ("N10_window",      _LN(1.4),        1150.0, "b"),
    ("N11_fund_share",  _LN(1.6),        2900.0, "a"),
    ("N02_syndicate",   _LN(2.5),          64.0, "a"),
    ("N12_gp_commit",   _LN(0.45),         48.0, "a"),
)
_A_ONLY = ("N01_resp_log2", "N09_resp_none", "N03_quartile", "N07_premium", "N11_fund_share")
_UNC = 0.21  # p(1-p) at the base rate: information per deal about a log-odds
_TRACE = []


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
    if CFG["level_n"] > 0:
        cols.append(np.clip(np.log(np.maximum(_f(t["sector_median_multiple"]), 0.1) / 11.0) / np.log(1.25), -3.5, 3.5))
    if CFG["sector_n"] > 0:
        sec = np.asarray(t[CFG["sector_key"]]).astype(int)
        for s_ in range(8):
            cols.append((sec == s_).astype(float))
    x = np.column_stack(cols)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _setup(xall):
    """Columns in use, prior means and prior precisions (per coefficient), from cue spread only."""
    notes = list(_NOTES)
    if CFG["level_n"] > 0:
        notes.append(("X_sector_median", 0.0, CFG["level_n"], "x"))
    if CFG["sector_n"] > 0:
        notes.extend(("X_sector_%d" % s_, 0.0, CFG["sector_n"], "x") for s_ in range(8))
    names = [n[0] for n in notes]
    use = np.array([(CFG["cues"] == "all") or (nm in _A_ONLY) for nm in names])
    mu = np.array([n[1] * (CFG["ss_discount"] if n[2] < 100.0 else 1.0) for n in notes]) * CFG["prior_scale"]
    if CFG["mode"] == "ridge0":
        mu = np.zeros_like(mu)
    cap = {"a": CFG["cap_a"], "b": CFG["cap_b"], "c": CFG["cap_c"], "x": 1e9}
    n_eff = np.array([min(n[2], cap[n[3]]) for n in notes])
    var = np.maximum(xall.var(axis=0), 1e-6)
    prec = _UNC * n_eff * var  # prior precision of a coefficient = information of n_eff deals
    return use, mu, prec


def _map_fit(x, y, mu, prec):
    """MAP logistic: intercept (weak prior) + coefficients with prior N(mu, 1/prec). Returns (alpha, beta)."""
    m, k = x.shape
    if m == 0 or CFG["mode"] == "prior":
        return 0.0, mu.copy()
    rate = (y.sum() + 0.6) / (m + 2.0)
    a_mu = float(np.log(rate / (1.0 - rate)))
    a_prec = 1.0 / 1.5 ** 2
    xb = np.column_stack([np.ones(m), x])
    w = np.concatenate([[a_mu], mu])
    pm = np.concatenate([[a_mu], mu])
    pp = np.concatenate([[a_prec], prec])
    for _ in range(40):
        p = _sig(xb @ w)
        g = xb.T @ (p - y) + pp * (w - pm)
        h = (xb * (p * (1.0 - p))[:, None]).T @ xb + np.diag(pp)
        step = np.linalg.solve(h, g)
        w = w - step
        if float(np.max(np.abs(step))) < 1e-9:
            break
    return float(w[0]), w[1:]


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


def _slope(xk, yk, yeark, periodk, xall, periodall, mu, prec):
    """Damping factor from leave-one-decision-year-out forecasts inside the known history."""
    a0 = CFG["a0"]
    years = np.unique(yeark)
    if CFG["damp"] != "loyo" or years.size < 2:
        return a0
    num, den, cnt = 0.0, 0.0, 0
    for yy in years:
        out = yeark == yy
        tr = ~out
        if tr.sum() < 5:
            continue
        _, beta = _map_fit(xk[tr], yk[tr], mu, prec)
        r_tr = float(yk[tr].mean())
        last = int(periodk[out].max())
        ref = (periodall > last - CFG["window"]) & (periodall <= last)
        c = _centre(xall[ref] @ beta, r_tr)
        d = _sig(c + xk[out] @ beta) - r_tr
        num += float(np.sum(d * (yk[out] - r_tr)))
        den += float(np.sum(d * d))
        cnt += int(out.sum())
    if cnt == 0 or den <= 0.0:
        return a0
    kappa = CFG["a_prior_n"] * den / cnt
    a = (num + kappa * a0) / (den + kappa)
    return float(min(max(a, 0.0), CFG["a_max"]))


def predict(history, current):
    n = current["deal_id"].shape[0]
    loss = _f(history["loss"])
    known = ~np.isnan(loss)
    if not known.any():
        return np.full(n, 0.5)
    r = float(loss[known].mean())
    xh, xc = _cues(history), _cues(current)
    xall = np.vstack([xh, xc])
    per_all = np.concatenate([_f(history["period"]), _f(current["period"])])
    use, mu, prec = _setup(xall)
    xh, xc, xall, mu, prec = xh[:, use], xc[:, use], xall[:, use], mu[use], prec[use]
    if CFG["sponsor_tau"] > 0:
        sh = np.asarray(history["sponsor"]).astype(np.int64)
        sc = np.asarray(current["sponsor"]).astype(np.int64)
        ids, cnt = np.unique(sh[known], return_counts=True)
        ids = ids[cnt >= CFG["sponsor_min"]]
        if ids.size:
            xh = np.column_stack([xh, (sh[:, None] == ids[None, :]).astype(float)])
            xc = np.column_stack([xc, (sc[:, None] == ids[None, :]).astype(float)])
            xall = np.vstack([xh, xc])
            mu = np.concatenate([mu, np.zeros(ids.size)])
            prec = np.concatenate([prec, np.full(ids.size, 1.0 / CFG["sponsor_tau"] ** 2)])
    yk, xk = loss[known], xh[known]
    _, beta = _map_fit(xk, yk, mu, prec)
    t = float(current["period"][0])
    ref = per_all > t - CFG["window"]
    c = _centre(xall[ref] @ beta, r)
    d = _sig(c + xc @ beta) - r
    a = _slope(xk, yk, _f(history["year"])[known], _f(history["period"])[known], xall, per_all, mu, prec)
    p = r + CFG["a_scale"] * a * d
    _TRACE.append((t, r, a, int(known.sum()), beta.copy()))
    return np.clip(p, 0.005, 0.995)
