"""Seat B.2, step 0: the regime numbers of the scalar control problem for THIS seat's forecast.

Reads only the public dev file.  Uses NO returns: every number here is a property of the forecast
(the target), so nothing in it is a score.  Output: s00_regime.txt.
  slow forecast (bp)  F = 5.8 * demeaned(f07 * f10)
  c   = 10 bp / cross-sectional sd of F in bp
  phi = persistence of F (time-series autocorrelation per asset; the IC decay is the scout's, M000006)
Run: uv run --no-project --python 3.12 --with numpy --with scipy python -I s00_regime.py
"""
import numpy as np

DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64)
T, N, K = X.shape


def dm(a):
    return a - a.mean(1, keepdims=True)


p = dm(X[:, :, 7] * X[:, :, 10])
F = 5.8 * p
f05 = dm(X[:, :, 5])
sd5 = X[:, :, 5].std(1)
burst = sd5 > 3.0
out = []
out.append("== s00 regime of the scalar control problem for the forecast F = 5.8 * demeaned(f07*f10) (public dev file, no returns used) ==")
out.append("days=%d assets=%d burst days (xs sd of f05 > 3)=%d ; largest xs sd of f05 on other days=%.3f ; smallest on burst days=%.3f" % (
    T, N, burst.sum(), sd5[~burst].max(), sd5[burst].min()))

xs_sd = F.std(1)
out.append("cross-sectional sd of F in bp: mean=%.3f median=%.3f p05=%.3f p95=%.3f ; pooled sd=%.3f" % (
    xs_sd.mean(), np.median(xs_sd), np.quantile(xs_sd, 0.05), np.quantile(xs_sd, 0.95), F.std()))
for nm, v in (("mean xs sd", xs_sd.mean()), ("median xs sd", np.median(xs_sd)), ("pooled sd", F.std())):
    out.append("c = 10 bp / %s = %.3f" % (nm, 10.0 / v))

# persistence of the forecast: per-asset time-series autocorrelation, pooled over assets
out.append("-- persistence of F: pooled time-series autocorrelation (sum over assets of lagged products / sum of squares), and phi = acf^(1/L) --")
den = (p * p).sum()
for L in (1, 2, 3, 5, 10, 21, 42):
    r = (p[L:] * p[:-L]).sum() / np.sqrt((p[L:] ** 2).sum() * (p[:-L] ** 2).sum())
    out.append("lag %2d: acf=%+.4f  phi=acf^(1/L)=%.4f" % (L, r, r ** (1.0 / L) if r > 0 else float("nan")))
# rank version (cross-sectional ranks), the scout's measure
rk = np.argsort(np.argsort(p, 1), 1).astype(float)
rk = rk - rk.mean(1, keepdims=True)
for L in (1, 5, 10):
    r = np.mean([np.corrcoef(rk[t], rk[t - L])[0, 1] for t in range(L, T)])
    out.append("rank autocorrelation lag %2d: %+.4f  phi=%.4f" % (L, r, r ** (1.0 / L)))
# factors
for k in (7, 10):
    z = dm(X[:, :, k])
    r1 = (z[1:] * z[:-1]).sum() / np.sqrt((z[1:] ** 2).sum() * (z[:-1] ** 2).sum())
    out.append("f%02d demeaned: lag-1 time-series autocorrelation=%+.4f" % (k, r1))
out.append("IC decay of the product (scout, M000006): L=0:+0.0268 L=1:+0.0258 L=2:+0.0250 L=3:+0.0248 L=5:+0.0206 L=10:+0.0136 L=21:+0.0041")
ic = {0: 0.0268, 1: 0.0258, 2: 0.0250, 3: 0.0248, 5: 0.0206, 10: 0.0136, 21: 0.0041}
for lags in ((1, 5, 10), (1, 2, 3, 5, 10), (1, 2, 3, 5, 10, 21)):
    num = sum(L * np.log(ic[L] / ic[0]) for L in lags)
    dd = sum(L * L for L in lags)
    out.append("phi from a log-linear fit through the origin of IC(L)/IC(0), lags %s: %.4f" % (str(lags), np.exp(num / dd)))

# shape of the forecast and of the day-to-day change (the scalar model assumes a Gaussian AR(1))
z = p / p.std()
out.append("-- shape: pooled excess kurtosis of F=%.2f ; E|F|/sd(F)=%.4f (Gaussian 0.7979)" % ((z ** 4).mean() - 3.0, np.abs(z).mean()))
dF = np.diff(F, axis=0)
out.append("day-to-day change of F: pooled sd=%.3f bp ; E|dF|=%.3f bp ; E|dF|/E|F|=%.4f ; Gaussian AR(1) with the lag-1 acf would give sd %.3f" % (
    dF.std(), np.abs(dF).mean(), np.abs(dF).mean() / np.abs(F).mean(),
    F.std() * np.sqrt(2 * (1 - (p[1:] * p[:-1]).sum() / np.sqrt((p[1:] ** 2).sum() * (p[:-1] ** 2).sum())))))

# the gross-1 slow target and its cross-sectional sd (the unit of the band half-width)
g = np.abs(F).sum(1)
tw = F / g[:, None]
tsd = tw.std(1)
out.append("-- slow target = F / sum|F| (gross 1): cross-sectional sd per day: mean=%.5f median=%.5f p05=%.5f p95=%.5f" % (
    tsd.mean(), np.median(tsd), np.quantile(tsd, 0.05), np.quantile(tsd, 0.95)))
out.append("day-to-day L1 change of the gross-1 slow target: mean=%.4f (turnover of the untreated slow book)" % np.abs(np.diff(tw, axis=0)).sum(1).mean())
# burst-day target
B = 4.9 * f05
full = F + np.where(burst[:, None], B, 0.0)
gf = np.abs(full).sum(1)
tf = full / gf[:, None]
out.append("burst days: xs sd of 4.9*demeaned f05 in bp: mean=%.2f ; ratio to the xs sd of F on the same days: mean=%.2f" % (
    B[burst].std(1).mean(), (B[burst].std(1) / F[burst].std(1)).mean()))
out.append("burst days: share of the gross-1 target's gross that is the slow leg, sum|F|/sum|F+burst|: mean=%.3f" % (g[burst] / gf[burst]).mean())
out.append("burst days: cross-sectional sd of the gross-1 full target: mean=%.5f ; L1 distance to the previous day's slow target: mean=%.3f" % (
    tf[burst].std(1).mean(), np.mean([np.abs(tf[t] - tw[t - 1]).sum() for t in np.where(burst)[0] if t > 0])))
with open(r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2/s00_regime.txt", "w") as fh:
    fh.write("\n".join(out) + "\n")
print("\n".join(out))
