"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Decompose the gain of a fixed-scale (never renormalised) book over a daily unit-gross book:
 (a) does expected pnl per unit gross rise with the day's forecast dispersion?
 (b) slow-moving normaliser (keeps level ~1, removes daily renormalisation)
 (c) level of ordinary gross
 (d) burst day: scale the whole blend down to the cap, or keep the slow legs and fit the overlay into the cap."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
def dm(a): return a - a.mean(1, keepdims=True)
def ema_panel(A, hl):
    a = 1 - 0.5 ** (1.0 / hl); out = np.empty_like(A); out[0] = A[0]
    for t in range(1, len(A)): out[t] = out[t-1] + a * (A[t] - out[t-1])
    return out
f01 = dm(X[:, :, 1]); f03 = dm(X[:, :, 3]); f05 = dm(X[:, :, 5]); p = dm(X[:, :, 7] * X[:, :, 10])
burst = X[:, :, 5].std(1) > 3
S = ema_panel(10.8 * f01 + 5.1 * f03 + 5.8 * p, 2)
mu5 = 4.7 * f05
disp = np.abs(S).sum(1)
print("daily forecast dispersion sum|S|: mean %.1f sd %.1f CV %.3f ; lag-1 autocorr %.3f" % (
    disp.mean(), disp.std(), disp.std() / disp.mean(), np.corrcoef(disp[1:], disp[:-1])[0, 1]))
unit = S / disp[:, None]
pnl_u = (unit * R).sum(1) * 1e4
q = np.quantile(disp, [0.2, 0.4, 0.6, 0.8]); e = np.r_[-np.inf, q, np.inf]
print("unit-gross slow book gross pnl (bp) by quintile of the day's dispersion (ordinary days):")
for i in range(5):
    m = (disp > e[i]) & (disp <= e[i + 1]) & ~burst
    print("  q%d disp %.0f: pnl %5.1f (se %.1f)  theory ~ proportional: %.1f" % (
        i + 1, disp[m].mean(), pnl_u[m].mean(), pnl_u[m].std() / np.sqrt(m.sum()), pnl_u[~burst].mean() * disp[m].mean() / disp[~burst].mean()))

def score(W, label):
    prev = np.zeros(N); net = np.empty(T); gro = np.empty(T); to = np.empty(T); gex = np.empty(T)
    for t in range(T):
        w = W[t] - W[t].mean(); g = np.abs(w).sum()
        if g > 1: w = w / g
        gro[t] = (w * R[t]).sum(); to[t] = np.abs(w - prev).sum(); net[t] = gro[t] - 0.001 * to[t]; gex[t] = np.abs(w).sum(); prev = w
    sh = lambda x: x.mean() / x.std() * np.sqrt(252)
    print("%-70s net %6.3f gross %6.2f to %.3f act %.2f mean gross %.2f" % (label, sh(net), sh(gro), to.mean(), (gex >= 0.5).mean(), gex.mean()))
    return net

def book(scale_series, k5=1.0, mode="blend"):
    W = S / scale_series[:, None]
    Wb = W.copy()
    for t in np.where(burst)[0]:
        if mode == "blend":
            Wb[t] = W[t] + k5 * mu5[t] / scale_series[t]
        else:  # keep slow legs, fit overlay into the cap by bisection on the overlay scale
            o = mu5[t] - mu5[t].mean(); lo, hi = 0.0, 1.0 / max(np.abs(o).sum(), 1e-12) * 2
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if np.abs(W[t] - W[t].mean() + mid * o).sum() > 1: hi = mid
                else: lo = mid
            Wb[t] = W[t] + k5 * lo * o
    return Wb
print()
score(book(disp), "daily unit gross + proportional blend (REF)")
sm = np.empty(T); a = 1 - 0.5 ** (1 / 60.0); sm[0] = disp[0]
for t in range(1, T): sm[t] = sm[t - 1] + a * (disp[t - 1] - sm[t - 1])     # causal 60-day trailing mean
score(book(sm), "normalise by trailing 60-day mean dispersion (level ~1)")
for g0 in (0.95, 0.9, 0.8, 0.7, 0.65, 0.6):
    score(book(np.full(T, disp.mean() / g0)), "fixed scale, mean ordinary gross %.2f, blend" % g0)
for g0 in (0.9, 0.8, 0.7, 0.6):
    score(book(np.full(T, disp.mean() / g0), mode="keep"), "fixed scale %.2f, keep slow legs + overlay fills cap" % g0)
for g0 in (0.8, 0.7):
    for k5 in (0.5, 0.75):
        score(book(np.full(T, disp.mean() / g0), k5=k5, mode="keep"), "fixed scale %.2f, keep slow legs + %.2f of cap-filling overlay" % (g0, k5))
# power on dispersion: weights ~ S * disp^(q-1)/const
for qv in (0.0, 0.5, 1.0, 1.5, 2.0):
    sc = disp ** (1 - qv); sc = sc * (disp.mean() ** qv / 0.7) / 1.0
    score(book(sc), "gross ~ dispersion^%.1f, mean ~0.7" % qv)
