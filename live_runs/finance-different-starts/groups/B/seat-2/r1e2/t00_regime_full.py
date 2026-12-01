"""Seat B.2, stage r1e2, step Y1: regime numbers of the scalar control problem for the GROUP'S FULL CARRIER.

Reads only the feature panel of the public dev file.  Uses NO returns: every number is a property of
the forecast (the target), so nothing here is a score.  Output: r1e2/t00_regime_full.txt
  slow forecast (bp)  S = 5.1 * demeaned(f03) + 5.8 * demeaned(f07 * f10)      (no f01)
  c   = 10 bp / cross-sectional sd of S in bp
  phi = persistence of S (pooled time-series autocorrelation per asset)
Run: uv run --no-project --python 3.12 --with numpy python -I r1e2/t00_regime_full.py
"""
import numpy as np

DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
OUT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2/r1e2/t00_regime_full.txt"
d = np.load(DATA)
X = d["features"].astype(np.float64)
T, N, K = X.shape


def dm(a):
    return a - a.mean(1, keepdims=True)


def acf(p, L):
    return float((p[L:] * p[:-L]).sum() / np.sqrt((p[L:] ** 2).sum() * (p[:-L] ** 2).sum()))


A3 = 5.1 * dm(X[:, :, 3])
AP = 5.8 * dm(X[:, :, 7] * X[:, :, 10])
S = A3 + AP
sd5 = X[:, :, 5].std(1)
burst = sd5 > 3.0
B = 4.9 * dm(X[:, :, 5])
out = []
out.append("== t00 regime of the scalar control problem for the FULL carrier S = 5.1*demeaned(f03) + 5.8*demeaned(f07*f10) (public dev features, no returns used) ==")
out.append("days=%d assets=%d burst days (xs sd of f05 > 3)=%d" % (T, N, burst.sum()))
for nm, F in (("f03 leg  5.1*f03", A3), ("product leg 5.8*f07*f10", AP), ("FULL carrier S", S)):
    xs = F.std(1)
    z = F / F.std()
    out.append("%-24s xs sd in bp: mean=%.3f median=%.3f p05=%.3f p95=%.3f pooled=%.3f | c=10/mean xs sd=%.3f | excess kurtosis=%.2f E|F|/sd=%.4f" % (
        nm, xs.mean(), np.median(xs), np.quantile(xs, 0.05), np.quantile(xs, 0.95), F.std(), 10.0 / xs.mean(), (z ** 4).mean() - 3.0, np.abs(z).mean()))
out.append("share of the full carrier's pooled variance: f03 leg %.3f, product leg %.3f ; mean daily cross-sectional correlation of the two legs %+.4f" % (
    A3.var() / S.var(), AP.var() / S.var(), np.mean([np.corrcoef(A3[t], AP[t])[0, 1] for t in range(T)])))
out.append("-- persistence: pooled time-series autocorrelation at lag L, and phi = acf^(1/L) --")
for nm, F in (("f03 leg", A3), ("product leg", AP), ("FULL carrier S", S)):
    out.append("%-15s %s" % (nm, " ".join("L=%d:%+.4f(phi %.4f)" % (L, acf(F, L), acf(F, L) ** (1.0 / L) if acf(F, L) > 0 else float("nan")) for L in (1, 2, 3, 5, 10, 21))))
dS = np.diff(S, axis=0)
out.append("day-to-day change of S: pooled sd=%.3f bp ; a Gaussian AR(1) with the lag-1 acf would give %.3f" % (dS.std(), S.std() * np.sqrt(2 * (1 - acf(S, 1)))))
# gross-1 slow target and its cross-sectional sd (the unit of the band half-width)
for nm, F in (("raw S", S),):
    g = np.abs(F).sum(1)
    tw = F / g[:, None]
    tsd = tw.std(1)
    out.append("gross-1 slow target %s / sum|.|: xs sd per day mean=%.5f median=%.5f p05=%.5f p95=%.5f ; untreated turnover (mean L1 change) %.4f" % (
        nm, tsd.mean(), np.median(tsd), np.quantile(tsd, 0.05), np.quantile(tsd, 0.95), np.abs(np.diff(tw, axis=0)).sum(1).mean()))
# the same after a causal per-asset EMA of S (half-life h days), started at day 0
for hl in (1.0, 2.0, 2.5, 3.0):
    al = 1.0 - 0.5 ** (1.0 / hl)
    E = np.empty_like(S)
    E[0] = S[0]
    for t in range(1, T):
        E[t] = E[t - 1] + al * (S[t] - E[t - 1])
    Ed = dm(E)
    g = np.abs(Ed).sum(1)
    tw = Ed / g[:, None]
    out.append("EMA half-life %.1f of S: pooled sd %.3f bp (ratio to raw %.3f) ; lag-1 acf %+.4f ; gross-1 target xs sd mean %.5f ; turnover of the gross-1 EMA book %.4f" % (
        hl, Ed.std(), Ed.std() / S.std(), acf(Ed, 1), tw.std(1).mean(), np.abs(np.diff(tw, axis=0)).sum(1).mean()))
# burst days
full = S + np.where(burst[:, None], B, 0.0)
gf = np.abs(full).sum(1)
g = np.abs(S).sum(1)
out.append("burst days: xs sd of 4.9*demeaned f05 in bp mean=%.2f ; ratio to the xs sd of S on the same days mean=%.2f ; share of the gross-1 target's gross that is the slow leg sum|S|/sum|S+burst| mean=%.3f" % (
    B[burst].std(1).mean(), (B[burst].std(1) / S[burst].std(1)).mean(), (g[burst] / gf[burst]).mean()))
txt = "\n".join(out) + "\n"
with open(OUT, "w") as fh:
    fh.write(txt)
print(txt)
