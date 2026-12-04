"""Writes the binary-logit candidates from one template; variants differ only in the prior table."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

TEMPLATE = '''"""__DOC__

Logistic regression for P(loss), refitted at every call on the outcomes known so far (no fit()).
Each slope has a Gaussian prior (mean, sd) in log-odds; the estimate is the posterior mode.
"""

import numpy as np

# (feature, prior mean, prior sd) in log-odds per unit of the feature
PRIORS = (
__PRIORS__
)
INTERCEPT_MEAN = -0.8   # about a 31% loss rate
INTERCEPT_SD = 1.0
CYCLICAL = (1, 4, 6)    # industrials, consumer discretionary, energy and materials (sample of note N05)
P_LO, P_HI = 0.02, 0.98


def _num(t, key, fill):
    v = np.asarray(t[key], dtype=float)
    return np.where(np.isfinite(v), v, fill)


def _design(t):
    n = np.asarray(t["deal_id"]).shape[0]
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
    cols["rollover_10"] = np.clip((_num(t, "management_rollover", 34.0) - 34.0) / 10.0, -3.4, 6.0)
    cols["days_halvings"] = np.clip(-np.log2(np.clip(_num(t, "days_to_decide", 15.0), 1.0, None) / 15.0), -2.8, 2.4)
    return np.column_stack([np.ones(n)] + [cols[name] for name, _, _ in PRIORS])


_MEAN = np.array([INTERCEPT_MEAN] + [m for _, m, _ in PRIORS], dtype=float)
_PREC = 1.0 / np.array([INTERCEPT_SD] + [s for _, _, s in PRIORS], dtype=float) ** 2


def _posterior_mode(X, y):
    b = _MEAN.copy()
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30.0, 30.0)))
        g = X.T @ (y - p) - _PREC * (b - _MEAN)
        H = (X * (p * (1.0 - p))[:, None]).T @ X + np.diag(_PREC)
        step = np.linalg.solve(H, g)
        size = float(np.max(np.abs(step)))
        if size > 1.0:
            step = step / size
        b = b + step
        if size < 1e-10:
            break
    return b


def predict(history, current):
    loss = np.asarray(history["loss"], dtype=float)
    known = np.isfinite(loss)
    b = _posterior_mode(_design(history)[known], loss[known])
    p = 1.0 / (1.0 + np.exp(-np.clip(_design(current) @ b, -30.0, 30.0)))
    return np.clip(p, P_LO, P_HI)
'''

L15, L22, L25, L07, L14, L08, L065, L16, L045 = 0.4055, 0.7885, 0.9163, -0.3567, 0.3365, -0.2231, -0.4308, 0.4700, -0.7985
FIX = 1e-4

VARIANTS = {
    "c01_allnotes_fixed": (
        "E1 control. Every usable note at face value (N06 needs a post-decision field and is left out); slopes fixed, only the intercept is learned.",
        [("resp_log2", L15, FIX), ("resp_missing", L065, FIX), ("synd_log2", L25, FIX), ("quart_lin", L22, FIX),
         ("first_time", L07, FIX), ("lev_cyc", L15, FIX), ("lev_other", L15, FIX), ("prem_25", L14, FIX),
         ("dtf_hinge", L16, FIX), ("gp_log2", L045, FIX), ("rollover_10", L08, FIX), ("days_halvings", L14, FIX)]),
    "c02_trusted_fixed": (
        "E2. Notes weighted by the kind of sample behind them, slopes fixed, only the intercept is learned: large multivariate samples at face value (N01, N03, N07, N09, N11; N05 in its own three sectors), tiny samples halved (N02, N12), survey / other population / univariate comparison dropped (N08, N04, N10).",
        [("resp_log2", L15, FIX), ("resp_missing", L065, FIX), ("synd_log2", L25 / 2, FIX), ("quart_lin", L22, FIX),
         ("lev_cyc", L15, FIX), ("prem_25", L14, FIX), ("dtf_hinge", L16, FIX), ("gp_log2", L045 / 2, FIX)]),
    "c03_map": (
        "E3. The prior means of E2, now as priors that the known outcomes update: sd 0.15-0.20 for the large-sample notes, 0.30 for the halved tiny-sample notes, first-time sponsors and leverage outside the N05 sectors centred near zero.",
        [("resp_log2", L15, 0.15), ("resp_missing", L065, 0.15), ("synd_log2", L25 / 2, 0.30), ("quart_lin", L22, 0.20),
         ("first_time", 0.0, 0.30), ("lev_cyc", L15, 0.15), ("lev_other", 0.10, 0.20), ("prem_25", L14, 0.15),
         ("dtf_hinge", L16, 0.20), ("gp_log2", L045 / 2, 0.30)]),
    "c11_map_tight": (
        "E9. Binary logit as c03 with every prior sd halved (the binary twin of c06).",
        [("resp_log2", L15, 0.075), ("resp_missing", L065, 0.075), ("synd_log2", L25 / 2, 0.15), ("quart_lin", L22, 0.10),
         ("first_time", 0.0, 0.15), ("lev_cyc", L15, 0.075), ("lev_other", 0.10, 0.10), ("prem_25", L14, 0.075),
         ("dtf_hinge", L16, 0.10), ("gp_log2", L045 / 2, 0.15)]),
    "c04_dataonly": (
        "E4 control. The twelve note features with zero-centred priors (sd 0.5): what the outcomes alone support, no note sizes.",
        [(k, 0.0, 0.5) for k in ("resp_log2", "resp_missing", "synd_log2", "quart_lin", "first_time", "lev_cyc", "lev_other",
                                 "prem_25", "dtf_hinge", "gp_log2", "rollover_10", "days_halvings")]),
}

if __name__ == "__main__":
    import sys
    for name in (sys.argv[1:] or list(VARIANTS)):
        doc, pri = VARIANTS[name]
        rows = "\n".join(f'    ("{k}", {m:.4f}, {s:g}),' for k, m, s in pri)
        src = TEMPLATE.replace("__DOC__", doc).replace("__PRIORS__", rows)
        with open(os.path.join(HERE, name + ".py"), "w", newline="\n") as fh:
            fh.write(src)
        print("wrote", name)
