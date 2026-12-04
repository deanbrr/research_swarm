"""Co-investment loss probability. Learns from `history` only (walk-forward on every split).

Coding of absent values follows the missing-indicator method: a 0/1 flag beside a value filled
with a constant that is the same in every call.
Two outcome models, chosen by CFG["model"]:
  "L": MAP logistic regression on loss.
  "M": ridge regression on log(multiple); the probability of a loss is the share of the (smoothed)
       residual distribution that falls below minus the fitted value, widened by coefficient
       uncertainty.
  "LM": mean of the two probabilities.
Priors are given on the log-odds scale as (cue, centre, sd); for "M" they are converted with the
residual scale of log(multiple) estimated from history.
"""
import math

import numpy as np

CFG = {'cues': [('x_lev', 0.0, 0.25),
          ('x_prem', 0.0, 0.25),
          ('x_growth', 0.0, 0.25),
          ('x_margin', 0.0, 0.25),
          ('f_noreq', 0.0, 0.25),
          ('x_resp', 0.0, 0.25),
          ('x_dtd', 0.0, 0.25),
          ('x_room', 0.0, 0.25),
          ('x_deck', 0.0, 0.25),
          ('x_site', 0.0, 0.25),
          ('x_synd', 0.0, 0.25),
          ('x_board', 0.0, 0.25),
          ('U', 0.0, 0.25)],
 'model': 'L'}

_SQ3PI = math.sqrt(3.0) / math.pi
_ITEMS = ("management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure")


def _f(d, key):
    return np.asarray(d[key], dtype=float)


def _fill(x, value):
    x = np.array(x, dtype=float, copy=True)
    x[~np.isfinite(x)] = value
    return x


def _features(d):
    f = {}
    rd = _f(d, "response_days")
    noreq = ~np.isfinite(rd)
    f["f_noreq"] = noreq.astype(float)
    f["x_resp"] = np.log2(np.clip(_fill(rd, 6.0), 0.5, 200.0) / 6.0)
    q = _f(d, "sponsor_prior_quartile")
    first = ~np.isfinite(q)
    f["f_first"] = first.astype(float)
    f["x_quart"] = np.clip(_fill(q, 2.5), 1.0, 4.0) - 2.5
    f["x_synd"] = np.log2(np.clip(_fill(_f(d, "syndicate_breadth"), 2.0), 1.0, 64.0) / 2.0)
    f["x_lev"] = np.clip(_fill(_f(d, "leverage"), 5.0), 0.0, 12.0) - 5.0
    em = np.clip(_fill(_f(d, "entry_multiple"), 11.0), 1.0, 60.0)
    sm = np.clip(_fill(_f(d, "sector_median_multiple"), 11.0), 1.0, 60.0)
    f["x_prem"] = np.clip(np.log(em / sm) / math.log(1.25), -5.0, 5.0)
    f["x_gp"] = np.log2(np.clip(_fill(_f(d, "gp_commitment"), 2.0), 0.1, 40.0) / 2.0)
    f["x_dtd"] = np.log2(np.clip(_fill(_f(d, "days_to_decide"), 15.0), 1.0, 400.0) / 15.0)
    f["x_d2f"] = np.clip((_fill(_f(d, "deal_to_fund_ratio"), 0.06) - 0.10) / 0.05, 0.0, 2.0)
    roll = _f(d, "management_rollover")
    f["f_roll"] = (~np.isfinite(roll)).astype(float)
    f["x_roll"] = (np.clip(_fill(roll, 35.0), 0.0, 100.0) - 35.0) / 10.0
    g = _f(d, "revenue_growth")
    f["f_growth"] = (~np.isfinite(g)).astype(float)
    f["x_growth"] = (np.clip(_fill(g, 7.5), -40.0, 60.0) - 7.5) / 10.0
    mg = _f(d, "ebitda_margin")
    f["f_margin"] = (~np.isfinite(mg)).astype(float)
    f["x_margin"] = (np.clip(_fill(mg, 21.5), -20.0, 70.0) - 21.5) / 10.0
    cc = _f(d, "customer_concentration")
    f["f_conc"] = (~np.isfinite(cc)).astype(float)
    f["x_conc"] = (np.clip(_fill(cc, 14.0), 0.0, 100.0) - 14.0) / 10.0
    tn = _f(d, "ceo_tenure")
    f["f_tenure"] = (~np.isfinite(tn)).astype(float)
    f["x_tenure"] = np.log(np.clip(_fill(tn, 6.0), 0.0, 60.0) + 1.0) - math.log(7.0)
    f["U"] = f["f_roll"] + f["f_growth"] + f["f_margin"] + f["f_conc"] + f["f_tenure"] - 0.7
    f["x_room"] = np.log2(np.clip(_fill(_f(d, "data_room_size"), 630.0), 10.0, 1e5) / 630.0)
    f["x_deck"] = (np.clip(_fill(_f(d, "deck_pages"), 63.0), 0.0, 300.0) - 63.0) / 20.0
    f["x_site"] = np.clip(_fill(_f(d, "site_visits"), 1.0), 0.0, 8.0) - 1.0
    f["x_board"] = np.clip(_fill(_f(d, "board_seats"), 0.6), 0.0, 3.0) - 0.6
    f["x_fee"] = np.clip(_fill(_f(d, "fee_terms"), 1.0), 0.0, 2.0) - 1.0
    f["x_auct"] = np.clip(_fill(_f(d, "auction_rounds"), 2.0), 1.0, 3.0) - 2.0
    f["x_adv"] = np.clip(_fill(_f(d, "advisor_tier"), 2.0), 1.0, 3.0) - 2.0
    sec = _fill(_f(d, "sector"), -1.0)
    for s in range(8):
        f["sec%d" % s] = (sec == s).astype(float)
    return f


def _sponsor_share(sponsor, period, unreported, m_hist):
    """Running share of unreported items over the sponsor's earlier offers, shrunk to the overall share."""
    n = sponsor.shape[0]
    overall = float(unreported[:m_hist].mean()) / 5.0 if m_hist > 0 else 0.14
    out = np.zeros(n)
    order = np.argsort(period, kind="stable")
    tot = {}
    cnt = {}
    i = 0
    while i < n:
        j = i
        while j < n and period[order[j]] == period[order[i]]:
            j += 1
        for k in range(i, j):
            idx = order[k]
            s = int(sponsor[idx])
            out[idx] = (tot.get(s, 0.0) + 3.0 * 5.0 * overall) / (5.0 * (cnt.get(s, 0) + 3.0)) - overall
        for k in range(i, j):
            idx = order[k]
            s = int(sponsor[idx])
            tot[s] = tot.get(s, 0.0) + float(unreported[idx])
            cnt[s] = cnt.get(s, 0) + 1
        i = j
    return out * 10.0


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _fit_logistic(X, y, mu, prec):
    b = mu.copy()
    p = X.shape[1]
    for _ in range(50):
        pr = _sigmoid(X @ b)
        grad = X.T @ (y - pr) - prec * (b - mu)
        H = (X * (pr * (1.0 - pr))[:, None]).T @ X + np.diag(prec) + 1e-8 * np.eye(p)
        step = np.linalg.solve(H, grad)
        big = np.max(np.abs(step))
        if big > 5.0:
            step = step * (5.0 / big)
        b = b + step
        if big < 1e-9:
            break
    pr = _sigmoid(X @ b)
    H = (X * (pr * (1.0 - pr))[:, None]).T @ X + np.diag(prec) + 1e-8 * np.eye(p)
    return b, np.linalg.inv(H)


def _prob_logistic(Xh, yh, Xc, mu, sd):
    prec = 1.0 / np.square(sd)
    b, cov = _fit_logistic(Xh, yh, mu, prec)
    eta = Xc @ b
    v = np.einsum("ij,jk,ik->i", Xc, cov, Xc)
    return _sigmoid(eta / np.sqrt(1.0 + math.pi * v / 8.0))


def _prob_multiple(Xh, lm, Xc, mu, sd, flat, huber):
    n, p = Xh.shape
    s = float(lm.std()) if n > 2 else 0.65
    s = min(max(s, 0.25), 2.0)
    w = np.ones(n)
    b = np.zeros(p)
    cov = np.eye(p)
    for _ in range(4):
        c = s * _SQ3PI
        mu0 = np.where(flat, mu, -c * mu)
        prec = np.where(flat, 1.0 / np.square(sd), 1.0 / np.square(c * sd))
        A = (Xh * w[:, None]).T @ Xh / (s * s) + np.diag(prec) + 1e-8 * np.eye(p)
        b = np.linalg.solve(A, Xh.T @ (w * lm) / (s * s) + prec * mu0)
        r = lm - Xh @ b
        cov = np.linalg.inv(A)
        dof = float(np.trace((Xh * w[:, None]).T @ Xh / (s * s) @ cov))
        if huber > 0.0:
            mad = float(np.median(np.abs(r - np.median(r)))) * 1.4826
            mad = max(mad, 0.1)
            w = np.minimum(1.0, huber * mad / np.maximum(np.abs(r), 1e-9))
        s_new = math.sqrt(float(np.sum(w * r * r)) / max(float(np.sum(w)) - dof, 1.0))
        s = min(max(s_new, 0.25), 2.0)
    r = lm - Xh @ b
    r = r - r.mean() * 0.0
    sr = max(float(r.std()), 0.1)
    h = 0.5 * sr * n ** (-0.2)
    keep = math.sqrt(max(1.0 - (h / sr) ** 2, 0.25))
    infl = math.sqrt(n / max(n - dof, 1.0))
    infl = min(infl, 1.5)
    mu_c = Xc @ b
    v = np.einsum("ij,jk,ik->i", Xc, cov, Xc)
    width = np.sqrt(h * h + v)
    z = (-mu_c[:, None] - infl * keep * r[None, :]) / width[:, None]
    return _sigmoid(1.702 * z).mean(axis=1)


def _drift_weight(flag_all, year_all, resolved_all):
    """Field-note rule: compare the flag's rate in resolved years with its rate since; shrink when it departs."""
    yrs_res = np.unique(year_all[resolved_all])
    yrs_new = np.unique(year_all[~resolved_all])
    yrs_res = np.array([y for y in yrs_res if y not in set(yrs_new.tolist())])
    if yrs_res.shape[0] < 4 or yrs_new.shape[0] < 2:
        return 1.0
    r_res = np.array([flag_all[year_all == y].mean() for y in yrs_res])
    r_new = np.array([flag_all[year_all == y].mean() for y in yrs_new])
    sd_year = max(float(r_res.std(ddof=1)), 0.02)
    z = (float(r_new.mean()) - float(r_res.mean())) / (sd_year * math.sqrt(1.0 / len(r_new) + 1.0 / len(r_res)))
    lim = CFG.get("drift", 0.0)
    if abs(z) <= lim:
        return 1.0
    return (lim / abs(z)) ** 2


def predict(history, current):
    n_cur = np.asarray(current["deal_id"]).shape[0]
    loss = np.asarray(history["loss"], dtype=float)
    mult = np.asarray(history["multiple"], dtype=float)
    m_hist = loss.shape[0]
    known = np.isfinite(loss)
    n_known = int(known.sum())
    if n_known == 0:
        return np.full(n_cur, 0.5)
    rate = float(loss[known].mean())
    if n_known < 8:
        return np.full(n_cur, min(max(rate, 0.02), 0.98))

    fh = _features(history)
    fc = _features(current)
    cues = list(CFG["cues"])
    names = [c[0] for c in cues]
    if "spU" in names:
        sp = np.concatenate([_f(history, "sponsor"), _f(current, "sponsor")])
        pe = np.concatenate([_f(history, "period"), _f(current, "period")])
        un = np.concatenate([fh["U"] + 0.7, fc["U"] + 0.7])
        share = _sponsor_share(sp, pe, un, m_hist)
        fh["spU"] = share[:m_hist]
        fc["spU"] = share[m_hist:]

    cols_h = [np.ones(m_hist)] + [fh[nm] for nm in names]
    cols_c = [np.ones(n_cur)] + [fc[nm] for nm in names]
    mu = [0.0] + [float(c[1]) for c in cues]
    sd = [1e3] + [float(c[2]) for c in cues]
    sec_sd = float(CFG.get("sector_sd", 0.0))
    if sec_sd > 0.0:
        for s in range(8):
            cols_h.append(fh["sec%d" % s])
            cols_c.append(fc["sec%d" % s])
            mu.append(0.0)
            sd.append(sec_sd)
    Xh_all = np.stack(cols_h, axis=1)
    Xc = np.stack(cols_c, axis=1)

    drift = float(CFG.get("drift", 0.0))
    if drift > 0.0:
        year_all = np.concatenate([_f(history, "year"), _f(current, "year")])
        res_all = np.concatenate([known, np.zeros(n_cur, dtype=bool)])
        for nm in CFG.get("drift_flags", ()):
            if nm in names:
                j = 1 + names.index(nm)
                flag_all = np.concatenate([fh[nm], fc[nm]])
                Xc[:, j] = Xc[:, j] * _drift_weight(flag_all, year_all, res_all)

    Xh = Xh_all[known]
    mu = np.array(mu)
    sd = np.array(sd)
    model = CFG["model"]
    out = []
    if model in ("L", "LM"):
        mu_l = mu.copy()
        mu_l[0] = math.log(max(rate, 0.02) / max(1.0 - rate, 0.02))
        sd_l = sd.copy()
        sd_l[0] = 3.0
        out.append(_prob_logistic(Xh, loss[known], Xc, mu_l, sd_l))
    if model in ("M", "LM"):
        ok = known & np.isfinite(mult) & (mult > 0)
        if int(ok.sum()) >= 8:
            lm = np.log(np.clip(mult[ok], 0.02, 100.0))
            flat = np.zeros(mu.shape[0], dtype=bool)
            flat[0] = True
            mu_m = mu.copy()
            mu_m[0] = float(lm.mean())
            sd_m = sd.copy()
            sd_m[0] = 3.0
            out.append(_prob_multiple(Xh_all[ok], lm, Xc, mu_m, sd_m, flat, float(CFG.get("huber", 0.0))))
        else:
            out.append(np.full(n_cur, rate))
    p = np.mean(np.stack(out, axis=0), axis=0)
    p = np.where(np.isfinite(p), p, rate)
    return np.clip(p, 0.01, 0.99)
