"""Liability BLUP: the probability that a co-investment loses capital, built the way livestock
genetic evaluation scores a yes/no trait.

* Threshold model: a loss is a continuous liability (log multiple) falling below a known threshold
  (multiple = 1). The record that is analysed is the liability of the resolved deals, not the 0/1 outcome.
  The liability enters as rank-based normal scores, with the threshold at the loss quantile, because
  log multiple is more peaked than a normal curve.
* Mixed model equations: one linear system. Cues are regressions shrunk toward prior means taken from
  the research notes (a credible note counts as several hundred deals, a weak one as a few dozen and at
  half its stated size); sector, decision year (cohort) and, optionally, sponsor are random classes.
* The forecast is Phi((threshold - mean) / spread). The spread keeps the residual variance, the
  variance of the unknown cohort effect of the current year and the estimation variance.

Everything is learned from `history` at each call; there is no `fit`.
"""
import math

import numpy as np
from scipy.special import ndtr, ndtri, stdtr
from scipy.stats import rankdata

CFG = {
    "record": "rank",        # "rank" normal scores of log multiple | "raw" log multiple | "binary" loss 0/1
    "link": "normal",        # "normal" | "t5" (raw record only)
    "use_notes": True,       # prior means from the notes (False: every prior mean is zero)
    "n_cred": 1000.0,         # deals a credible note is worth
    "n_weak": 50.0,          # deals a weak note is worth
    "w_weak": 0.5,           # share of a weak note's stated size used as its prior mean
    "unnoted": False,        # also regress on the cues no note speaks about
    "n_un": 300.0,           # deals behind the zero prior of an un-noted cue
    "sector_ratio": 0.03,    # var(sector effect) / var(residual); 0 switches the class off
    "year_ratio": 0.03,      # var(cohort effect) / var(residual)
    "sponsor_ratio": 0.0,    # var(sponsor effect) / var(residual)
    "probit": 1.7,           # logit coefficient / probit coefficient
    "nu0": 20.0,             # weight of the prior residual sd
}

_SEG = (1, 4, 6)             # sectors of note N05: industrials, consumer discretionary, energy and materials
_L = math.log
# cue -> (log odds ratio of a loss per unit of the cue as coded in _cues, "c" credible | "w" weak)
_NOTES = {
    "rd_log2": (_L(1.5), "c"),             # N01, 2,300 deals, adjusted
    "rd_miss": (_L(0.65), "c"),            # N09, same data
    "q_c": (_L(2.2) / 3.0, "c"),           # N03, 3,100 deals
    "prem": (_L(1.4) / _L(1.25), "c"),     # N07, 2,700 deals, adjusted
    "dfr_band": (_L(1.6), "c"),            # N11, 2,900 deals, adjusted
    "lev_seg": (_L(1.5), "c"),             # N05 inside its three sectors
    "lev_out": (_L(1.5), "w"),             # N05 outside its sectors
    "syn_log2": (_L(2.5), "w"),            # N02, 64 deals
    "gp_log2": (_L(0.45), "w"),            # N12, 48 deals
    "dtd_halv": (_L(1.4), "w"),            # N10, unadjusted
    "roll": (_L(0.8), "w"),                # N08, survey
    "q_miss": (_L(0.7), "w"),              # N04, other segment
}
_NOTED = ["rd_log2", "rd_miss", "q_c", "prem", "dfr_band", "lev_seg", "lev_out", "syn_log2", "gp_log2",
          "dtd_halv", "roll", "q_miss"]
_EXTRA = ["roll_miss"]
_UNNOTED = ["fee", "auct", "adv", "ldroom", "deck", "visits", "board", "growth", "growth_miss", "margin",
            "margin_miss", "conc", "conc_miss", "tenure", "tenure_miss", "lage", "lemp", "lsecmed", "dfr_low",
            "dfr_high", "reg1", "reg2"]
_S_REF = {"rank": 0.9, "raw": 0.65}
_DBG = {}


def _num(d, key):
    return np.asarray(d[key], dtype=float)


def _filled(x, value):
    miss = ~np.isfinite(x)
    return np.where(miss, value, x), miss


def _cues(d):
    f = {}
    rd, rd_miss = _filled(_num(d, "response_days"), 6.0)
    f["rd_log2"] = np.log2(np.maximum(rd, 0.5) / 6.0)
    f["rd_miss"] = rd_miss.astype(float)
    f["syn_log2"] = np.log2(np.maximum(_filled(_num(d, "syndicate_breadth"), 2.0)[0], 1.0) / 2.0)
    q, q_miss = _filled(_num(d, "sponsor_prior_quartile"), 2.5)
    f["q_c"] = q - 2.5
    f["q_miss"] = q_miss.astype(float)
    lev = _filled(_num(d, "leverage"), 5.0)[0] - 5.0
    sector = np.asarray(d["sector"]).astype(int)
    seg = np.isin(sector, _SEG)
    f["lev_seg"] = np.where(seg, lev, 0.0)
    f["lev_out"] = np.where(seg, 0.0, lev)
    entry = np.maximum(_filled(_num(d, "entry_multiple"), 11.0)[0], 0.1)
    secmed = np.maximum(_filled(_num(d, "sector_median_multiple"), 11.0)[0], 0.1)
    f["prem"] = np.log(entry / secmed)
    roll, roll_miss = _filled(_num(d, "management_rollover"), 34.0)
    f["roll"] = (roll - 34.0) / 10.0
    f["roll_miss"] = roll_miss.astype(float)
    f["dtd_halv"] = -np.log2(np.maximum(_filled(_num(d, "days_to_decide"), 15.0)[0], 1.0) / 15.0)
    dfr = _filled(_num(d, "deal_to_fund_ratio"), 0.06)[0]
    f["dfr_band"] = (np.clip(dfr, 0.10, 0.20) - 0.10) / 0.05
    f["gp_log2"] = np.log2(np.maximum(_filled(_num(d, "gp_commitment"), 2.0)[0], 0.05) / 2.0)
    if CFG["unnoted"]:
        f["fee"] = _filled(_num(d, "fee_terms"), 1.0)[0] - 1.0
        f["auct"] = _filled(_num(d, "auction_rounds"), 2.0)[0] - 2.0
        f["adv"] = _filled(_num(d, "advisor_tier"), 2.0)[0] - 2.0
        f["ldroom"] = np.log(np.maximum(_filled(_num(d, "data_room_size"), 630.0)[0], 1.0) / 630.0)
        f["deck"] = (_filled(_num(d, "deck_pages"), 63.0)[0] - 63.0) / 20.0
        f["visits"] = _filled(_num(d, "site_visits"), 1.0)[0] - 1.0
        f["board"] = _filled(_num(d, "board_seats"), 1.0)[0] - 1.0
        g, gm = _filled(_num(d, "revenue_growth"), 7.5)
        f["growth"] = (g - 7.5) / 10.0
        f["growth_miss"] = gm.astype(float)
        m, mm = _filled(_num(d, "ebitda_margin"), 21.75)
        f["margin"] = (m - 21.75) / 10.0
        f["margin_miss"] = mm.astype(float)
        c, cm = _filled(_num(d, "customer_concentration"), 14.0)
        f["conc"] = (c - 14.0) / 10.0
        f["conc_miss"] = cm.astype(float)
        t, tm = _filled(_num(d, "ceo_tenure"), 6.1)
        f["tenure"] = np.log(np.maximum(t, 0.1) / 6.1)
        f["tenure_miss"] = tm.astype(float)
        f["lage"] = np.log(np.maximum(_filled(_num(d, "company_age"), 22.0)[0], 1.0) / 22.0)
        f["lemp"] = np.log(np.maximum(_filled(_num(d, "employees"), 870.0)[0], 1.0) / 870.0)
        f["lsecmed"] = np.log(secmed / 11.0)
        f["dfr_low"] = (np.minimum(dfr, 0.10) - 0.06) / 0.05
        f["dfr_high"] = (np.maximum(dfr, 0.20) - 0.20) / 0.05
        region = np.asarray(d["region"]).astype(int)
        f["reg1"] = (region == 1).astype(float)
        f["reg2"] = (region == 2).astype(float)
    return f, sector


def _classes(values, levels):
    return (np.asarray(values)[:, None] == np.asarray(levels)[None, :]).astype(float)


def _base_rate(history, n_cur):
    loss = _num(history, "loss")
    known = np.isfinite(loss)
    rate = float(loss[known].mean()) if known.any() else 0.3
    return np.full(n_cur, min(max(rate, 0.02), 0.98))


def _predict(history, current):
    n_cur = int(np.asarray(current["deal_id"]).shape[0])
    mult = _num(history, "multiple")
    loss = _num(history, "loss")
    res = np.isfinite(mult) & np.isfinite(loss)
    n = int(res.sum())
    if n < 8:
        return _base_rate(history, n_cur)

    record = CFG["record"]
    names = _NOTED + _EXTRA + (_UNNOTED if CFG["unnoted"] else [])
    fh, sec_h = _cues(history)
    fc, sec_c = _cues(current)

    # the record and its threshold
    lm = np.log(np.maximum(mult[res], 0.01))
    k = float(loss[res].sum())
    if record == "rank":
        y = ndtri((rankdata(lm) - 0.5) / n)
        thr = float(ndtri((k + 0.5) / (n + 1.0)))
    elif record == "raw":
        y = lm
        thr = 0.0
    else:
        y = loss[res]
        thr = 0.0
    p_bar = (k + 0.5) / (n + 1.0)

    # prior means and prior precisions of the cue regressions
    all_rows = {c: np.concatenate([fh[c], fc[c]]) for c in names}
    prior_mean = np.zeros(len(names))
    prior_prec = np.zeros(len(names))
    for j, c in enumerate(names):
        var = max(float(np.var(all_rows[c])), 1e-4)
        if c in _NOTES:
            lor, kind = _NOTES[c]
            weight = 1.0 if kind == "c" else CFG["w_weak"]
            n0 = CFG["n_cred"] if kind == "c" else CFG["n_weak"]
            if CFG["use_notes"]:
                if record == "binary":
                    prior_mean[j] = weight * lor * p_bar * (1.0 - p_bar)
                else:
                    prior_mean[j] = -weight * lor / CFG["probit"] * _S_REF[record]
        else:
            n0 = CFG["n_un"]
        prior_prec[j] = n0 * var

    # design: intercept, cues, then the random classes
    cols_h = [np.ones(n)] + [fh[c][res] for c in names]
    cols_c = [np.ones(n_cur)] + [fc[c] for c in names]
    lam = [0.0] + list(prior_prec)
    mean = [0.0] + list(prior_mean)
    Wh = np.column_stack(cols_h)
    Wc = np.column_stack(cols_c)
    extra_var = 0.0
    if CFG["sector_ratio"] > 0:
        Wh = np.column_stack([Wh, _classes(sec_h[res], range(8))])
        Wc = np.column_stack([Wc, _classes(sec_c, range(8))])
        lam += [1.0 / CFG["sector_ratio"]] * 8
        mean += [0.0] * 8
    if CFG["year_ratio"] > 0:
        yr_h = np.asarray(history["year"]).astype(int)[res]
        levels = np.unique(yr_h)
        Wh = np.column_stack([Wh, _classes(yr_h, levels)])
        Wc = np.column_stack([Wc, np.zeros((n_cur, len(levels)))])
        lam += [1.0 / CFG["year_ratio"]] * len(levels)
        mean += [0.0] * len(levels)
        extra_var += CFG["year_ratio"]          # the cohort effect of the current year is unknown
    if CFG["sponsor_ratio"] > 0:
        sp_h = np.asarray(history["sponsor"]).astype(int)[res]
        sp_c = np.asarray(current["sponsor"]).astype(int)
        levels = np.unique(np.concatenate([sp_h, sp_c]))
        Wh = np.column_stack([Wh, _classes(sp_h, levels)])
        Wc = np.column_stack([Wc, _classes(sp_c, levels)])
        lam += [1.0 / CFG["sponsor_ratio"]] * len(levels)
        mean += [0.0] * len(levels)
    lam = np.asarray(lam)
    mean = np.asarray(mean)
    Wh = np.nan_to_num(Wh)
    Wc = np.nan_to_num(Wc)

    # mixed model equations
    WtW = Wh.T @ Wh
    C = WtW + np.diag(lam)
    Cinv = np.linalg.inv(C)
    beta = Cinv @ (Wh.T @ y + lam * mean)
    mu = Wc @ beta
    if record == "binary":
        p = mu
    else:
        resid = y - Wh @ beta
        dof = float(np.sum(Cinv * WtW))
        s_ref = _S_REF[record]
        sigma2 = (float(resid @ resid) + CFG["nu0"] * s_ref * s_ref) / (max(n - dof, 1.0) + CFG["nu0"])
        h = np.einsum("ij,jk,ik->i", Wc, Cinv, Wc)
        spread = np.sqrt(sigma2 * (1.0 + extra_var + h))
        z = (thr - mu) / spread
        p = stdtr(5.0, z / math.sqrt(0.6)) if CFG["link"] == "t5" else ndtr(z)
        _DBG["mu"], _DBG["spread"], _DBG["thr"], _DBG["beta"], _DBG["names"] = mu, spread, thr, beta, names
    return np.where(np.isfinite(p), p, p_bar)


def predict(history, current):
    n_cur = int(np.asarray(current["deal_id"]).shape[0])
    try:
        base = _base_rate(history, n_cur)
    except Exception:
        base = np.full(n_cur, 0.3)
    try:
        p = np.asarray(_predict(history, current), dtype=float).reshape(-1)
        if p.shape[0] != n_cur:
            p = base
    except Exception:
        _DBG["fallbacks"] = _DBG.get("fallbacks", 0) + 1
        p = base
    p = np.where(np.isfinite(p), p, base)
    return np.clip(p, 0.01, 0.99)
