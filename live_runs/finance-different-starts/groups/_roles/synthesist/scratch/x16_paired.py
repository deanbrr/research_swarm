"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Robustness of two refinements against a reference book with the SAME forecast (in-sample slopes):
 B1 = fixed scale (causal: expanding mean of past dispersion / g0), B2 = band instead of EMA.
Paired Sharpe difference with a day-bootstrap SE; by halves; and what a 355-day slice could resolve."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
def dm(a): return a - a.mean(1, keepdims=True)
def ema_panel(A, hl):
    if hl <= 0: return A.copy()
    a = 1 - 0.5 ** (1.0 / hl); out = np.empty_like(A); out[0] = A[0]
    for t in range(1, len(A)): out[t] = out[t-1] + a * (A[t] - out[t-1])
    return out
f01 = dm(X[:, :, 1]); f03 = dm(X[:, :, 3]); f05 = dm(X[:, :, 5]); p = dm(X[:, :, 7] * X[:, :, 10])
burst = X[:, :, 5].std(1) > 3
slow = 10.8 * f01 + 5.1 * f03 + 5.8 * p; mu5 = 4.7 * f05

def series(mode="unit", hl=2, g0=0.7, band_sd=0.0, start=0):
    S = ema_panel(slow, hl); disp = np.abs(S).sum(1)
    cs = np.cumsum(disp); exp_mean = np.r_[disp[0], cs[:-1] / np.arange(1, T)]     # mean of dispersion over days < t
    sdS = slow.std(1); cs2 = np.cumsum(sdS); exp_sd = np.r_[sdS[0], cs2[:-1] / np.arange(1, T)]
    w = np.zeros(N); prev = np.zeros(N); net = np.empty(T); gex = np.empty(T); to = np.empty(T)
    for t in range(T):
        sc = disp[t] if mode == "unit" else exp_mean[t] / g0
        tg = S[t] / sc
        if band_sd > 0:
            delta = band_sd * exp_sd[t] / (exp_mean[t] / (g0 if mode != "unit" else 1.0))
            dlt = tg - w; w = w + np.sign(dlt) * np.maximum(np.abs(dlt) - delta, 0.0)
        else:
            w = tg
        out = w + (mu5[t] / sc if burst[t] else 0)
        out = out - out.mean(); g = np.abs(out).sum()
        if g > 1: out = out / g
        net[t] = (out * R[t]).sum() - 0.001 * np.abs(out - prev).sum(); to[t] = np.abs(out - prev).sum(); gex[t] = np.abs(out).sum(); prev = out
    return net[start:], gex[start:], to[start:]

sh = lambda x: x.mean() / x.std() * np.sqrt(252)
def paired(a, b, nboot=4000, block=5, seed=0):
    rng = np.random.default_rng(seed); n = len(a); nb = n // block
    idx0 = np.arange(nb * block).reshape(nb, block); diffs = np.empty(nboot)
    for i in range(nboot):
        pick = idx0[rng.integers(0, nb, nb)].ravel(); diffs[i] = sh(b[pick]) - sh(a[pick])
    return sh(b) - sh(a), diffs.std()

A, gA, tA = series("unit", hl=2)
B1, g1, t1 = series("fixed", hl=2, g0=0.7)
B2, g2, t2 = series("unit", hl=1, band_sd=0.3)
B3, g3, t3 = series("fixed", hl=1, g0=0.7, band_sd=0.3)
print("A  unit gross, EMA2            : turnover %.3f active %.2f" % (tA.mean(), (gA >= 0.5).mean()))
print("B1 fixed causal scale g0=0.7   : turnover %.3f active %.2f mean gross %.2f" % (t1.mean(), (g1 >= 0.5).mean(), g1.mean()))
print("B2 unit gross, EMA1 + band 0.3 : turnover %.3f active %.2f" % (t2.mean(), (g2 >= 0.5).mean()))
print("B3 both                        : turnover %.3f active %.2f mean gross %.2f" % (t3.mean(), (g3 >= 0.5).mean(), g3.mean()))
for nm, B in (("B1-A", B1), ("B2-A", B2), ("B3-A", B3)):
    dS, se = paired(A, B)
    rho = np.corrcoef(A, B)[0, 1]
    h1 = sh(B[:750]) - sh(A[:750]); h2 = sh(B[750:]) - sh(A[750:])
    th = [sh(B[i:i + 500]) - sh(A[i:i + 500]) for i in (0, 500, 1000)]
    print("%s: relative gain %+.1f%% ; z on 1500 days %.1f ; corr %.4f ; by half %+.1f%% %+.1f%% ; by third %s ; implied z on a 355-day slice %.1f" % (
        nm, 100 * dS / sh(A), dS / se, rho, 100 * h1 / sh(A[:750]), 100 * h2 / sh(A[750:]),
        " ".join("%+.1f%%" % (100 * x / sh(A)) for x in th), dS / se * np.sqrt(355 / 1500)))
