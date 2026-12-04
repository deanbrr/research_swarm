"""Leave-one-decision-year-out deviance of regression variants on the public table (570 known deals).

A data diagnostic for the data-rich regime (about 530 training outcomes per fold): which prior width and
which likelihood predict the held-out year's losses best. Not an evaluator score.
"""
import numpy as np
from scipy.optimize import minimize

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
loss = d["loss"]
known = ~np.isnan(loss)
y = loss[known]
N = int(known.sum())
mult = d["multiple"][known]
yr = d["year"][known]

NAMES = ["resp_log2", "resp_missing", "synd_log2", "quart_lin", "first_time", "lev_cyc", "lev_other", "prem_25",
         "dtf_hinge", "gp_log2", "rollover_10", "days_halvings"]


def design(d):
    f = {}
    r = d["response_days"]
    miss = np.isnan(r)
    f["resp_log2"] = np.where(miss, 0.0, np.log2(np.where(miss, 6.0, r) / 6.0))
    f["resp_missing"] = miss.astype(float)
    f["synd_log2"] = np.log2(d["syndicate_breadth"] / 2.0)
    q = d["sponsor_prior_quartile"]
    qm = np.isnan(q)
    f["quart_lin"] = np.where(qm, 0.0, (np.where(qm, 2.5, q) - 2.5) / 3.0)
    f["first_time"] = qm.astype(float)
    cyc = np.isin(d["sector"], [1, 4, 6])
    f["lev_cyc"] = (d["leverage"] - 5.0) * cyc
    f["lev_other"] = (d["leverage"] - 5.0) * (~cyc)
    f["prem_25"] = np.clip((d["entry_multiple"] / d["sector_median_multiple"] - 1.0) / 0.25, -2.5, 4.0)
    f["dtf_hinge"] = (np.clip(d["deal_to_fund_ratio"], 0.10, 0.20) - 0.10) / 0.05
    f["gp_log2"] = np.log2(d["gp_commitment"] / 2.0)
    ro = d["management_rollover"]
    f["rollover_10"] = (np.where(np.isnan(ro), 34.0, ro) - 34.0) / 10.0
    f["days_halvings"] = -np.log2(d["days_to_decide"] / 15.0)
    return np.column_stack([f[k] for k in NAMES])


XS = design(d)[known]
L15, L22, L25, L14, L065, L16, L045 = 0.4055, 0.7885, 0.9163, 0.3365, -0.4308, 0.4700, -0.7985
M_TRUST = np.array([L15, L065, L25 / 2, L22, 0.0, L15, 0.10, L14, L16, L045 / 2, 0.0, 0.0])
S_TRUST = np.array([0.15, 0.15, 0.30, 0.20, 0.30, 0.15, 0.20, 0.15, 0.20, 0.30, 1e-4, 1e-4])
S_FIXED = np.full(12, 1e-4)
M_FIXED = M_TRUST.copy()
M_FIXED[[4, 6]] = 0.0


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_binary(X, yy, mean, prec_mat, a_mean=-0.8, a_sd=1.0):
    """MAP of intercept + slopes; prec_mat is the prior precision matrix of the slopes."""
    p = X.shape[1]
    Xa = np.column_stack([np.ones(len(yy)), X])
    m = np.r_[a_mean, mean]
    Pm = np.zeros((p + 1, p + 1))
    Pm[0, 0] = 1.0 / a_sd ** 2
    Pm[1:, 1:] = prec_mat
    b = m.copy()
    for _ in range(100):
        pr = sig(Xa @ b)
        g = Xa.T @ (yy - pr) - Pm @ (b - m)
        H = (Xa * (pr * (1 - pr))[:, None]).T @ Xa + Pm
        step = np.linalg.solve(H, g)
        sz = np.max(np.abs(step))
        if sz > 1:
            step /= sz
        b += step
        if sz < 1e-10:
            break
    return b


def fit_ordinal(X, mm, cuts, loss_cut, mean, prec_mat, q=None):
    """Proportional-odds MAP on the categories of the multiple cut at `cuts`; returns (intercept of loss cut, slopes)."""
    K = len(cuts)
    cat = np.searchsorted(np.asarray(cuts), mm, side="right")  # 0..K ; mult<cuts[0] -> 0
    p = X.shape[1]
    if q is None:
        q = np.array([0.112, 0.2, 0.314, 0.439, 0.619, 0.746, 0.889])[[[0.6, 0.8, 1.0, 1.25, 1.6, 2.1, 3.0].index(c) for c in cuts]]
    a0 = np.log(q / (1 - q))
    t0 = np.r_[a0[0], np.log(np.diff(a0))]

    def unpack(th):
        a = np.r_[th[0], th[0] + np.cumsum(np.exp(th[1:K]))]
        return a, th[K:]

    def nll(th):
        a, b = unpack(th)
        eta = X @ b
        up = np.where(cat < K, sig(np.r_[a, 0.0][np.minimum(cat, K)] + eta), 1.0)
        lo = np.where(cat > 0, sig(np.r_[0.0, a][cat] + eta), 0.0)
        pi = np.clip(up - lo, 1e-300, None)
        dv = b - mean
        return -np.sum(np.log(pi)) + 0.5 * dv @ prec_mat @ dv + 0.5 * np.sum((th[:K] - t0) ** 2)

    r = minimize(nll, np.r_[t0, mean], method="BFGS", options={"gtol": 1e-7, "maxiter": 500})
    a, b = unpack(r.x)
    return np.r_[a[list(cuts).index(loss_cut)], b]


def prec_diag(s):
    return np.diag(1.0 / s ** 2)


def prec_rank1(s, m, tau):
    cov = np.diag(s ** 2) + tau ** 2 * np.outer(m, m)
    return np.linalg.inv(cov)


VARIANTS = {
    "intercept only": lambda Xt, yt, mt: fit_binary(Xt, yt, np.zeros(12), prec_diag(S_FIXED)),
    "trusted notes fixed": lambda Xt, yt, mt: fit_binary(Xt, yt, M_FIXED, prec_diag(S_FIXED)),
    "map sd x0.5": lambda Xt, yt, mt: fit_binary(Xt, yt, M_TRUST, prec_diag(S_TRUST * 0.5)),
    "map sd x1 (c03)": lambda Xt, yt, mt: fit_binary(Xt, yt, M_TRUST, prec_diag(S_TRUST)),
    "map sd x2": lambda Xt, yt, mt: fit_binary(Xt, yt, M_TRUST, prec_diag(np.where(S_TRUST > 1e-3, S_TRUST * 2, S_TRUST))),
    "map sd x4": lambda Xt, yt, mt: fit_binary(Xt, yt, M_TRUST, prec_diag(np.where(S_TRUST > 1e-3, S_TRUST * 4, S_TRUST))),
    "map sd x1 + trust scale 0.3": lambda Xt, yt, mt: fit_binary(Xt, yt, M_TRUST, prec_rank1(S_TRUST, M_TRUST, 0.3)),
    "map sd x1 + trust scale 0.6": lambda Xt, yt, mt: fit_binary(Xt, yt, M_TRUST, prec_rank1(S_TRUST, M_TRUST, 0.6)),
    "data only sd 0.5 (c04)": lambda Xt, yt, mt: fit_binary(Xt, yt, np.zeros(12), prec_diag(np.full(12, 0.5))),
    "ordinal 0.8/1/1.25 sd x1": lambda Xt, yt, mt: fit_ordinal(Xt, mt, (0.8, 1.0, 1.25), 1.0, M_TRUST, prec_diag(S_TRUST)),
    "ordinal 0.8/1/1.25 sd x2": lambda Xt, yt, mt: fit_ordinal(Xt, mt, (0.8, 1.0, 1.25), 1.0, M_TRUST, prec_diag(np.where(S_TRUST > 1e-3, S_TRUST * 2, S_TRUST))),
    "ordinal 0.6..1.6 sd x1": lambda Xt, yt, mt: fit_ordinal(Xt, mt, (0.6, 0.8, 1.0, 1.25, 1.6), 1.0, M_TRUST, prec_diag(S_TRUST)),
    "ordinal 0.6..3.0 sd x1": lambda Xt, yt, mt: fit_ordinal(Xt, mt, (0.6, 0.8, 1.0, 1.25, 1.6, 2.1, 3.0), 1.0, M_TRUST, prec_diag(S_TRUST)),
}

if __name__ == "__main__":
    print("held-out log-likelihood per deal (higher is better), leave one decision year out, 570 deals, 15 folds")
    ref = None
    out = {}
    for name, fn in VARIANTS.items():
        ll = np.zeros(N)
        for t in range(15):
            te = yr == t
            b = fn(XS[~te], y[~te], mult[~te])
            pr = np.clip(sig(b[0] + XS[te] @ b[1:]), 1e-6, 1 - 1e-6)
            ll[te] = y[te] * np.log(pr) + (1 - y[te]) * np.log(1 - pr)
        out[name] = ll
    ref = out["map sd x1 (c03)"]
    for name, ll in out.items():
        diff = ll - ref
        ysum = np.array([diff[yr == t].sum() for t in range(15)])
        se = np.sqrt(15 / 14 * np.sum((ysum - ysum.mean()) ** 2)) / N
        print(f"{name:30s} mean loglik {ll.mean():+.5f}   minus c03 {diff.mean():+.5f} (year-clustered se {se:.5f})")
    print("\nfull-table posterior modes (all 570 deals)")
    for name in ["map sd x1 (c03)", "map sd x2", "map sd x1 + trust scale 0.3", "ordinal 0.8/1/1.25 sd x1", "ordinal 0.6..3.0 sd x1"]:
        b = VARIANTS[name](XS, y, mult)
        print(f"{name:30s} a={b[0]:+.3f} " + " ".join(f"{k}={v:+.3f}" for k, v in zip(NAMES[:10], b[1:11])))
