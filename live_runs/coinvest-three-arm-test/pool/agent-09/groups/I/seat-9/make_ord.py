"""Writes the ordinal (cumulative-logit) candidates from one template."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

TEMPLATE = '''"""__DOC__

P(loss) from a cumulative-logit regression of the five-year multiple, refitted at every call on the
outcomes known so far (no fit(); walk-forward on every split).

  logit P(multiple < c | deal) = a_c + x.b (+ x_extra.g on the cuts above 1)      for c in CUTS
  P(loss) = P(multiple < 1)

The slopes b are log odds ratios of a loss, so the research notes enter as Gaussian priors on them:
large multivariate samples at face value, tiny samples halved with a wide sd, a survey, another
population and a one-variable comparison not used. Cutting the multiple at several values instead of
only at 1 tells the regression how far each deal ended from the loss line; the estimate is the
posterior mode.
"""

import numpy as np
from scipy.optimize import minimize

# (feature, prior mean, prior sd) in log-odds of a loss per unit of the feature
PRIORS = (
__PRIORS__
)
CUTS = __CUTS__                 # cuts of the multiple; 1.0 is the loss line
CUT_SHARE = __SHARES__          # rough share of deals below each cut, centre of a weak prior on a_c
EXTRA = __EXTRA__               # features with their own extra slope on the cuts above 1
EXTRA_SD = 1.0
CYCLICAL = (1, 4, 6)            # industrials, consumer discretionary, energy and materials (sample of note N05)
P_LO, P_HI = 0.02, 0.98

_NAMES = [name for name, _, _ in PRIORS]
_MEAN = np.array([m for _, m, _ in PRIORS], dtype=float)
_PREC = 1.0 / np.array([s for _, _, s in PRIORS], dtype=float) ** 2
_CUTS = np.array(CUTS, dtype=float)
_K = len(CUTS)
_KLOSS = int(np.argmin(np.abs(_CUTS - 1.0)))
_W = (_CUTS > 1.0 + 1e-9).astype(float)
_EX = [_NAMES.index(name) for name in EXTRA]
_A0 = np.log(np.array(CUT_SHARE, dtype=float) / (1.0 - np.array(CUT_SHARE, dtype=float)))
_T0 = np.concatenate([_A0[:1], np.log(np.diff(_A0))])


def _num(t, key, fill):
    v = np.asarray(t[key], dtype=float)
    return np.where(np.isfinite(v), v, fill)


def _design(t):
    cols = {}
    r = np.asarray(t["response_days"], dtype=float)
    asked = np.isfinite(r)
    cols["resp_log2"] = np.where(asked, np.clip(np.log2(np.clip(np.where(asked, r, 6.0), 0.5, None) / 6.0), -2.6, 3.0), 0.0)
    cols["resp_missing"] = (~asked).astype(float)
    cols["synd_log2"] = np.clip(np.log2(np.clip(_num(t, "syndicate_breadth", 3.0), 1.0, None) / 2.0), -1.0, 3.4)
    q = np.asarray(t["sponsor_prior_quartile"], dtype=float)
    has_q = np.isfinite(q)
    cols["quart_lin"] = np.where(has_q, (np.clip(np.where(has_q, q, 2.5), 1.0, 4.0) - 2.5) / 3.0, 0.0)
    cols["first_time"] = (~has_q).astype(float)
    lev = np.clip(_num(t, "leverage", 5.0) - 5.0, -3.5, 4.0)
    cyc = np.isin(np.asarray(t["sector"]), CYCLICAL)
    cols["lev_cyc"] = lev * cyc
    cols["lev_other"] = lev * (~cyc)
    ratio = _num(t, "entry_multiple", 11.0) / np.clip(_num(t, "sector_median_multiple", 11.0), 1e-6, None)
    cols["prem_25"] = np.clip((ratio - 1.0) / 0.25, -2.5, 4.0)
    cols["dtf_hinge"] = (np.clip(_num(t, "deal_to_fund_ratio", 0.06), 0.10, 0.20) - 0.10) / 0.05
    cols["gp_log2"] = np.clip(np.log2(np.clip(_num(t, "gp_commitment", 2.0), 0.05, None) / 2.0), -3.2, 2.4)
__MORE_COLS__    return np.column_stack([cols[name] for name in _NAMES])


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _intervals(loss, mult):
    """Each known outcome as an interval of cuts: (has lower cut, its index, has upper cut, its index)."""
    seen = np.isfinite(mult)
    cat = np.searchsorted(_CUTS, np.where(seen, mult, 1.0), side="right")
    has_lo = np.where(seen, cat > 0, loss < 0.5)
    has_up = np.where(seen, cat < _K, loss > 0.5)
    il = np.where(seen, np.maximum(cat - 1, 0), _KLOSS)
    iu = np.where(seen, np.minimum(cat, _K - 1), _KLOSS)
    return has_lo, il, has_up, iu


def _mode(X, loss, mult):
    """Posterior mode: (intercept of the loss cut, slopes)."""
    p = X.shape[1]
    G = len(_EX)
    has_lo, il, has_up, iu = _intervals(loss, mult)
    Z = X[:, _EX]

    def unpack(th):
        a = np.concatenate([th[:1], th[0] + np.cumsum(np.exp(np.clip(th[1:_K], -20.0, 5.0)))])
        return a, th[_K:_K + p], th[_K + p:]

    def objective(th):
        a, b, g = unpack(th)
        eta = X @ b
        zg = Z @ g if G else 0.0
        Fu = np.where(has_up, _sig(a[iu] + eta + _W[iu] * zg), 1.0)
        Fl = np.where(has_lo, _sig(a[il] + eta + _W[il] * zg), 0.0)
        fu = np.where(has_up, Fu * (1.0 - Fu), 0.0)
        fl = np.where(has_lo, Fl * (1.0 - Fl), 0.0)
        pi = np.clip(Fu - Fl, 1e-12, None)
        val = -np.sum(np.log(pi)) + 0.5 * np.sum(_PREC * (b - _MEAN) ** 2) + 0.5 * np.sum((th[:_K] - _T0) ** 2)
        gb = X.T @ (-(fu - fl) / pi) + _PREC * (b - _MEAN)
        if G:
            val += 0.5 * np.sum(g ** 2) / EXTRA_SD ** 2
            gg = Z.T @ (-(fu * _W[iu] - fl * _W[il]) / pi) + g / EXTRA_SD ** 2
        else:
            gg = np.zeros(0)
        ga = np.zeros(_K)
        np.add.at(ga, iu[has_up], (-fu / pi)[has_up])
        np.add.at(ga, il[has_lo], (fl / pi)[has_lo])
        tail = np.cumsum(ga[::-1])[::-1]
        gt = np.concatenate([tail[:1], np.exp(np.clip(th[1:_K], -20.0, 5.0)) * tail[1:]]) + (th[:_K] - _T0)
        return val, np.concatenate([gt, gb, gg])

    start = np.concatenate([_T0, _MEAN, np.zeros(G)])
    res = minimize(objective, start, jac=True, method="BFGS", options={"gtol": 1e-6, "maxiter": 2000})
    a, b, _ = unpack(res.x)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise FloatingPointError("mode not finite")
    return float(a[_KLOSS]), b


def _fallback(X, loss):
    """Note slopes as they are; only the intercept from the known outcomes."""
    eta = X @ _MEAN
    a = _A0[_KLOSS]
    for _ in range(50):
        p = _sig(a + eta)
        step = (np.sum(loss - p) - (a - _A0[_KLOSS])) / (np.sum(p * (1.0 - p)) + 1.0)
        a += float(np.clip(step, -1.0, 1.0))
        if abs(step) < 1e-10:
            break
    return float(a), _MEAN.copy()


def predict(history, current):
    loss = np.asarray(history["loss"], dtype=float)
    known = np.isfinite(loss)
    X = _design(history)[known]
    y = loss[known]
    mult = np.asarray(history["multiple"], dtype=float)[known]
    try:
        a, b = _mode(X, y, mult)
    except Exception:
        a, b = _fallback(X, y)
    p = _sig(a + _design(current) @ b)
    p = np.where(np.isfinite(p), p, _sig(_A0[_KLOSS]))
    return np.clip(p, P_LO, P_HI)
'''

L15, L22, L25, L14, L065, L16, L045 = 0.4055, 0.7885, 0.9163, 0.3365, -0.4308, 0.4700, -0.7985
BASE = [("resp_log2", L15, 0.15), ("resp_missing", L065, 0.15), ("synd_log2", L25 / 2, 0.30), ("quart_lin", L22, 0.20),
        ("first_time", 0.0, 0.30), ("lev_cyc", L15, 0.15), ("lev_other", 0.10, 0.20), ("prem_25", L14, 0.15),
        ("dtf_hinge", L16, 0.20), ("gp_log2", L045 / 2, 0.30)]
C7 = (0.6, 0.8, 1.0, 1.25, 1.6, 2.1, 3.0)
S7 = (0.11, 0.20, 0.31, 0.44, 0.62, 0.75, 0.89)
C3 = (0.8, 1.0, 1.25)
S3 = (0.20, 0.31, 0.44)


def scaled(k):
    return [(n, m, s * k) for n, m, s in BASE]


VARIANTS = {
    "c05_ord7_q": ("E5. Seven cuts of the multiple, an extra slope for sponsor quartile on the cuts above 1, note priors as in c03.", scaled(1.0), C7, S7, ("quart_lin",)),
    "c06_ord7_q_tight": ("E6. As c05 with every prior sd halved.", scaled(0.5), C7, S7, ("quart_lin",)),
    "c07_ord7_q_loose": ("E7. As c05 with every prior sd doubled.", scaled(2.0), C7, S7, ("quart_lin",)),
    "c10_ord7_q_apriori": ("E8 control. As c05, but every note enters at face value as the prior mean, with a prior sd set only by the kind of sample behind it (no look at the public outcomes): large multivariate samples 0.15-0.20, N05 outside its sectors 0.30, survey 0.20, one-variable comparison 0.25, other population 0.35, tiny samples 0.45.",
                           [("resp_log2", L15, 0.15), ("resp_missing", L065, 0.15), ("synd_log2", L25, 0.45), ("quart_lin", L22, 0.20),
                            ("first_time", -0.3567, 0.35), ("lev_cyc", L15, 0.15), ("lev_other", L15, 0.30), ("prem_25", L14, 0.15),
                            ("dtf_hinge", L16, 0.20), ("gp_log2", L045, 0.45), ("rollover_10", -0.2231, 0.20), ("days_halvings", L14, 0.25)],
                           C7, S7, ("quart_lin",)),
    "c08_ord3": ("E8. Three cuts close to the loss line (0.8, 1.0, 1.25), plain proportional odds, note priors as in c03.", scaled(1.0), C3, S3, ()),
    "c09_ord7_po": ("E9. Seven cuts, plain proportional odds (no extra quartile slope), note priors as in c03.", scaled(1.0), C7, S7, ()),
}

if __name__ == "__main__":
    want = sys.argv[1:] or list(VARIANTS)
    for name in want:
        doc, pri, cuts, shares, extra = VARIANTS[name]
        rows = "\n".join(f'    ("{k}", {m:.4f}, {s:g}),' for k, m, s in pri)
        more = ""
        if any(k in ("rollover_10", "days_halvings") for k, _, _ in pri):
            nl = chr(10)
            more = ('    cols["rollover_10"] = np.clip((_num(t, "management_rollover", 34.0) - 34.0) / 10.0, -3.4, 6.0)' + nl
                    + '    cols["days_halvings"] = np.clip(-np.log2(np.clip(_num(t, "days_to_decide", 15.0), 1.0, None) / 15.0), -2.8, 2.4)' + nl)
        src = (TEMPLATE.replace("__MORE_COLS__", more).replace("__DOC__", doc).replace("__PRIORS__", rows).replace("__CUTS__", repr(tuple(cuts)))
               .replace("__SHARES__", repr(tuple(shares))).replace("__EXTRA__", repr(tuple(extra))))
        with open(os.path.join(HERE, name + ".py"), "w", newline="\n") as fh:
            fh.write(src)
        print("wrote", name)
