"""Partial proportional odds: does quartile (or leverage) need its own slope on the cuts above 1?
Then leave-one-year-out held-out log-likelihood of the ordinal variants (data diagnostic, not an evaluator score)."""
import numpy as np
from scipy.optimize import check_grad

from explore6 import XS, y, mult, yr, N, NAMES, M_TRUST, S_TRUST, sig, fit_binary, prec_diag
from ordfit import fit_ordinal

P10 = slice(0, 10)
X10 = XS[:, :10]
M10, S10 = M_TRUST[:10], S_TRUST[:10]
iq, il = NAMES.index("quart_lin"), NAMES.index("lev_cyc")
C3, C4, C5, C7 = (0.8, 1.0, 1.25), (0.6, 0.8, 1.0, 1.25), (0.6, 0.8, 1.0, 1.25, 1.6), (0.6, 0.8, 1.0, 1.25, 1.6, 2.1, 3.0)


def w_step(cuts):
    return [1.0 if c > 1.0 else 0.0 for c in cuts]


def w_ramp(cuts):
    k = list(cuts).index(1.0)
    return [float(max(j - k, 0)) for j in range(len(cuts))]


# gradient check
a, b, g, r, fun = fit_ordinal(X10, mult, C5, w_step(C5), [iq], M10, S10, return_all=True)
rng = np.random.default_rng(0)
th = r.x + 0.05 * rng.standard_normal(len(r.x))
print("gradient check (should be ~1e-5 or less):", check_grad(lambda t: fun(t)[0], lambda t: fun(t)[1], th))
print("converged:", r.success, r.message, "iterations", r.nit)

print("\n=== likelihood-ratio tests of extra slopes on the cuts above 1 (weak priors: sd 10 on slopes) ===")
WM, WS = np.zeros(10), np.full(10, 10.0)
for cname, cuts in [("0.6..1.6", C5), ("0.6..3.0", C7)]:
    base = fit_ordinal(X10, mult, cuts, w_step(cuts), [], WM, WS, return_all=True)
    for label, cols, wf in [("quartile, step", [iq], w_step), ("quartile, ramp", [iq], w_ramp), ("lev_cyc, step", [il], w_step),
                            ("quartile+lev_cyc, step", [iq, il], w_step), ("all ten, step", list(range(10)), w_step)]:
        alt = fit_ordinal(X10, mult, cuts, wf(cuts), cols, WM, WS, sd_gamma=10.0, return_all=True)
        lr = 2 * (base[3].fun - alt[3].fun)
        print(f"cuts {cname}: extra slope for {label:24s} LR={lr:6.2f} df={len(cols)} gamma={np.round(alt[2], 3)}  quart loss-slope {alt[1][iq]:+.3f} (PO {base[1][iq]:+.3f})  lev_cyc {alt[1][il]:+.3f} (PO {base[1][il]:+.3f})")

print("\n=== leave-one-year-out held-out log-likelihood per deal ===")
VAR = {
    "binary sd x1 (c03)": lambda Xt, yt, mt: fit_binary(Xt, yt, M10, prec_diag(S10)),
    "binary fixed": lambda Xt, yt, mt: fit_binary(Xt, yt, np.where(np.isin(np.arange(10), [4, 6]), 0.0, M10), prec_diag(np.full(10, 1e-4))),
    "ord3 PO x1": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C3, w_step(C3), [], M10, S10)],
    "ord4 PO x1": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C4, w_step(C4), [], M10, S10)],
    "ord5 PO x1": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C5, w_step(C5), [], M10, S10)],
    "ord5 q-step x1": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C5, w_step(C5), [iq], M10, S10)],
    "ord5 q-ramp x1": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C5, w_ramp(C5), [iq], M10, S10)],
    "ord7 PO x1": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C7, w_step(C7), [], M10, S10)],
    "ord7 q-step x1": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C7, w_step(C7), [iq], M10, S10)],
    "ord7 q+lev step x1": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C7, w_step(C7), [iq, il], M10, S10)],
    "ord7 all-step x1": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C7, w_step(C7), list(range(10)), M10, S10, sd_gamma=0.3)],
    "ord7 q-step x0.5": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C7, w_step(C7), [iq], M10, S10 * 0.5)],
    "ord7 q-step x2": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C7, w_step(C7), [iq], M10, S10 * 2)],
    "ord5 q-step x0.5": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C5, w_step(C5), [iq], M10, S10 * 0.5)],
}
out = {}
for name, fn in VAR.items():
    ll = np.zeros(N)
    for t in range(15):
        te = yr == t
        res = fn(X10[~te], y[~te], mult[~te])
        a0, bb = res[0], np.asarray(res[1:]).ravel()
        pr = np.clip(sig(a0 + X10[te] @ bb), 1e-6, 1 - 1e-6)
        ll[te] = y[te] * np.log(pr) + (1 - y[te]) * np.log(1 - pr)
    out[name] = ll
ref = out["binary sd x1 (c03)"]
for name, ll in out.items():
    diff = ll - ref
    ysum = np.array([diff[yr == t].sum() for t in range(15)])
    se = np.sqrt(15 / 14 * np.sum((ysum - ysum.mean()) ** 2)) / N
    print(f"{name:22s} mean loglik {ll.mean():+.5f}   minus c03 {diff.mean():+.5f} (year-clustered se {se:.5f})")

print("\nfull-table modes")
for name in ["ord5 q-step x1", "ord7 q-step x1", "ord7 q+lev step x1", "ord7 q-step x0.5"]:
    res = VAR[name](X10, y, mult)
    print(f"{name:22s} a={res[0]:+.3f} " + " ".join(f"{k}={v:+.3f}" for k, v in zip(NAMES[:10], np.asarray(res[1:]).ravel())))
