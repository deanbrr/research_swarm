"""(1) Are the two top cuts (2.1, 3.0) proportional to the rest?  (2) Calibration slope of held-out
log-odds in leave-one-year-out fits (data diagnostic, not an evaluator score)."""
import numpy as np
from scipy.optimize import minimize

from explore6 import XS, y, mult, yr, N, NAMES, M_TRUST, S_TRUST, sig, fit_binary, prec_diag
from ordfit import fit_ordinal

X10 = XS[:, :10]
M10, S10 = M_TRUST[:10], S_TRUST[:10]
iq = NAMES.index("quart_lin")
C5, C7 = (0.6, 0.8, 1.0, 1.25, 1.6), (0.6, 0.8, 1.0, 1.25, 1.6, 2.1, 3.0)
step = lambda cuts: [1.0 if c > 1.0 else 0.0 for c in cuts]

print("=== (1) extra slopes on the cuts 2.1 and 3.0 only (weak priors), 7-cut model ===")
WM, WS = np.zeros(10), np.full(10, 10.0)
top = [1.0 if c >= 2.0 else 0.0 for c in C7]
base = fit_ordinal(X10, mult, C7, top, [], WM, WS, return_all=True)
alt = fit_ordinal(X10, mult, C7, top, list(range(10)), WM, WS, sd_gamma=10.0, return_all=True)
print(f"all ten features: LR={2 * (base[3].fun - alt[3].fun):.2f} on 10 df; extra slopes: " + " ".join(f"{k}={v:+.2f}" for k, v in zip(NAMES[:10], alt[2])))
for j, k in enumerate(NAMES[:10]):
    a1 = fit_ordinal(X10, mult, C7, top, [j], WM, WS, sd_gamma=10.0, return_all=True)
    print(f"   {k:14s} LR={2 * (base[3].fun - a1[3].fun):5.2f} extra slope {a1[2][0]:+.3f}")

print("\n=== (2) leave-one-year-out: calibration of held-out log-odds ===")
VAR = {
    "binary fixed": lambda Xt, yt, mt: fit_binary(Xt, yt, np.where(np.isin(np.arange(10), [4, 6]), 0.0, M10), prec_diag(np.full(10, 1e-4))),
    "binary sd x1 (c03)": lambda Xt, yt, mt: fit_binary(Xt, yt, M10, prec_diag(S10)),
    "ord5 q-step x1": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C5, step(C5), [iq], M10, S10)],
    "ord7 q-step x1": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C7, step(C7), [iq], M10, S10)],
    "ord5 q-step x0.5": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C5, step(C5), [iq], M10, S10 * 0.5)],
    "ord5 q-step x2": lambda Xt, yt, mt: np.r_[fit_ordinal(Xt, mt, C5, step(C5), [iq], M10, S10 * 2.0)],
}
for name, fn in VAR.items():
    lo = np.zeros(N)
    for t in range(15):
        te = yr == t
        res = fn(X10[~te], y[~te], mult[~te])
        lo[te] = res[0] + X10[te] @ np.asarray(res[1:]).ravel()
    pr = np.clip(sig(lo), 1e-6, 1 - 1e-6)
    ll = np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr))

    def nll(th):
        z = th[0] + th[1] * lo
        return np.sum(np.logaddexp(0, z) - y * z)
    r = minimize(nll, np.array([0.0, 1.0]), method="BFGS")
    H = r.hess_inv
    print(f"{name:20s} held-out loglik {ll:+.5f}  calibration intercept {r.x[0]:+.3f} slope {r.x[1]:.3f} (se {np.sqrt(H[1, 1]):.3f})  mean p {pr.mean():.3f} vs loss rate {y.mean():.3f}")
