"""Cumulative-logit (proportional odds) posterior mode on cuts of the multiple, with optional
non-proportional slopes on the cuts above the loss cut. Used by the offline diagnostics; the candidate
carries its own copy of this code."""
import numpy as np
from scipy.optimize import minimize


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def fit_ordinal(X, mult, cuts, w, np_cols, mean, sd, sd_gamma=1.0, q=None, sd_t=1.0, return_all=False):
    """
    X [n,p] features; mult [n] multiples; cuts increasing, must contain 1.0.
    w [K] multiplier of the extra slopes at each cut (0 at and below the loss cut).
    np_cols: indices of the features with an extra slope on the upper cuts.
    mean, sd: Gaussian prior of the p slopes.  Returns (a_loss, beta) or everything.
    """
    cuts = np.asarray(cuts, dtype=float)
    K = len(cuts)
    w = np.asarray(w, dtype=float)
    n, p = X.shape
    G = len(np_cols)
    cat = np.searchsorted(cuts, mult, side="right")          # 0..K
    has_up = cat < K
    has_lo = cat > 0
    iu = np.minimum(cat, K - 1)                               # index of the upper cut (valid where has_up)
    il = np.maximum(cat - 1, 0)                               # index of the lower cut (valid where has_lo)
    Z = X[:, np_cols] if G else np.zeros((n, 0))
    if q is None:
        q = np.clip(np.array([(mult < c).mean() for c in cuts]), 0.02, 0.98)
    a0 = np.log(q / (1 - q))
    t0 = np.r_[a0[0], np.log(np.clip(np.diff(a0), 0.05, None))]
    prec = 1.0 / np.asarray(sd, dtype=float) ** 2
    mean = np.asarray(mean, dtype=float)

    def unpack(th):
        a = np.r_[th[0], th[0] + np.cumsum(np.exp(th[1:K]))]
        return a, th[K:K + p], th[K + p:]

    def fun(th):
        a, b, g = unpack(th)
        eta = X @ b
        zg = Z @ g if G else 0.0
        u = a[iu] + eta + w[iu] * zg
        l = a[il] + eta + w[il] * zg
        Fu = np.where(has_up, sig(u), 1.0)
        Fl = np.where(has_lo, sig(l), 0.0)
        fu = np.where(has_up, Fu * (1 - Fu), 0.0)
        fl = np.where(has_lo, Fl * (1 - Fl), 0.0)
        pi = np.clip(Fu - Fl, 1e-12, None)
        val = -np.sum(np.log(pi)) + 0.5 * np.sum(prec * (b - mean) ** 2) + 0.5 * np.sum((th[:K] - t0) ** 2) / sd_t ** 2
        d_eta = -(fu - fl) / pi
        gb = X.T @ d_eta + prec * (b - mean)
        if G:
            val += 0.5 * np.sum(g ** 2) / sd_gamma ** 2
            gg = Z.T @ (-(fu * w[iu] - fl * w[il]) / pi) + g / sd_gamma ** 2
        else:
            gg = np.zeros(0)
        ga = np.zeros(K)
        np.add.at(ga, iu[has_up], (-fu / pi)[has_up])
        np.add.at(ga, il[has_lo], (fl / pi)[has_lo])
        tail = np.cumsum(ga[::-1])[::-1]                      # sum over k >= j of ga
        gt = np.r_[tail[0], np.exp(th[1:K]) * tail[1:]] + (th[:K] - t0) / sd_t ** 2
        return val, np.r_[gt, gb, gg]

    th0 = np.r_[t0, mean, np.zeros(G)]
    r = minimize(fun, th0, jac=True, method="BFGS", options={"gtol": 1e-6, "maxiter": 1000})
    a, b, g = unpack(r.x)
    k_loss = int(np.argmin(np.abs(cuts - 1.0)))
    if return_all:
        return a, b, g, r, fun
    return a[k_loss], b
