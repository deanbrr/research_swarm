"""scout.1 / s05: anatomy of the three features that do not look like the other nine:
f05 (extreme tails), f08 (fat tails), f09 (mostly one common daily factor).
Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s05_anomalies.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s05_anomalies.txt")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


z = np.load(DATA, allow_pickle=False)
X = z["features"].astype(np.float64)
R = z["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rx = R - R.mean(axis=1, keepdims=True)          # market-demeaned label


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def ranks(a):
    return stats.rankdata(a, axis=1)


def tstat(v):
    v = np.asarray(v, dtype=float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(v.size))


P("== s05 anatomy of f05, f08, f09 (public dev split) ==")

# ------------------------------------------------------------------ f05
x = X[:, :, 5]
P()
P("######## f05 ########")
P("-- pooled quantiles of f05 --")
qs = (0.1, 1, 5, 25, 50, 75, 95, 99, 99.9)
P(" ".join(f"p{q}={np.percentile(x, q):+.3f}" for q in qs))
core = np.abs(x) <= 3
P(f"share of cells with |f05| > 3: {1 - core.mean():.4f}; > 5: {(np.abs(x) > 5).mean():.4f}; > 10: {(np.abs(x) > 10).mean():.4f}; > 20: {(np.abs(x) > 20).mean():.5f}")
P(f"std of cells with |f05| <= 3: {x[core].std():.4f}; std of cells with |f05| > 3: {x[~core].std():.4f}")
P("-- are the large values concentrated in particular days or particular assets? --")
big = np.abs(x) > 5
perday = big.sum(axis=1)
perasset = big.sum(axis=0)
P(f"cells with |f05| > 5: {int(big.sum())}; expected per day if spread evenly = {big.mean() * N:.2f}")
P("days by number of such cells: " + " ".join(f"{c}:{int((perday == c).sum())}" for c in range(0, int(perday.max()) + 1)))
lam = big.mean() * N
P("Poisson/binomial expectation for the same counts: " + " ".join(
    f"{c}:{T * stats.binom.pmf(c, N, big.mean()):.1f}" for c in range(0, int(perday.max()) + 1)))
P(f"per asset count of such cells: min={int(perasset.min())} median={int(np.median(perasset))} max={int(perasset.max())} "
  f"(binomial sd about {np.sqrt(T * big.mean() * (1 - big.mean())):.1f} around {T * big.mean():.1f})")
bd = big.astype(float)
P(f"lag-1 autocorrelation of the indicator |f05|>5 within asset (mean over assets): "
  f"{np.mean([np.corrcoef(bd[1:, i], bd[:-1, i])[0, 1] for i in range(N)]):+.4f}")
dcount = perday - perday.mean()
P(f"lag-1 autocorrelation of the daily count of such cells: {(dcount[1:] * dcount[:-1]).sum() / (dcount * dcount).sum():+.4f}")
P("-- scale mixture test: lag-1 autocorrelation of |f05| within asset, and kurtosis by asset --")
ax = np.abs(x)
P(f"mean over assets of lag-1 autocorr of |f05|: {np.mean([np.corrcoef(ax[1:, i], ax[:-1, i])[0, 1] for i in range(N)]):+.4f}")
P(f"cross-sectional sd of f05 per day: p05={np.percentile(x.std(axis=1), 5):.3f} p50={np.percentile(x.std(axis=1), 50):.3f} "
  f"p95={np.percentile(x.std(axis=1), 95):.3f} max={x.std(axis=1).max():.3f}")
P("-- label (market-demeaned, bp) by signed bucket of f05: is the relation linear into the tails? --")
edges = [-np.inf, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, np.inf]
P("bucket              n     mean_f05   mean_label_bp   se_bp   label_bp_per_unit_f05")
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (x > lo) & (x <= hi)
    lab = Rx[m] * 1e4
    P(f"({lo:+6.1f},{hi:+6.1f}] {int(m.sum()):7d} {x[m].mean():+10.3f} {lab.mean():+13.2f} {lab.std(ddof=1) / np.sqrt(lab.size):7.2f} "
      f"{lab.mean() / x[m].mean():+12.2f}")
P("-- pooled OLS slope of the market-demeaned label on f05 (bp per unit), by region of |f05| --")
for name, m in (("|f05|<=3", np.abs(x) <= 3), ("3<|f05|<=10", (np.abs(x) > 3) & (np.abs(x) <= 10)), ("|f05|>10", np.abs(x) > 10), ("all", np.ones_like(x, bool))):
    xv, yv = x[m], Rx[m] * 1e4
    b = (xv * yv).sum() / (xv * xv).sum()
    se = np.sqrt(((yv - b * xv) ** 2).sum() / (xv.size - 1) / (xv * xv).sum())
    P(f"{name:12s}: n={xv.size:6d} slope={b:+.3f} bp per unit, se={se:.3f}, t={b / se:+.2f}")
P("-- daily Spearman IC of f05 with the label, split by whether the day holds a large value --")
ic = rowcorr(ranks(x), ranks(R))
hasbig = perday > 0
P(f"days with no |f05|>5 cell: n={int((~hasbig).sum())} mean_IC={ic[~hasbig].mean():+.5f} t={tstat(ic[~hasbig]):+.2f}")
P(f"days with at least one:    n={int(hasbig.sum())} mean_IC={ic[hasbig].mean():+.5f} t={tstat(ic[hasbig]):+.2f}")
P("-- daily Pearson IC of f05 with the label after clipping f05 at +/-c --")
for c in (1, 2, 3, 5, 10, np.inf):
    icp = rowcorr(np.clip(x, -c, c), R)
    P(f"clip at {c}: mean Pearson IC={icp.mean():+.5f} t={tstat(icp):+.2f}")
P("-- daily cross-sectional regression slope of the label on f05 (bp per unit of f05), mean over days --")
xc = x - x.mean(axis=1, keepdims=True)
slope = (xc * Rx).sum(axis=1) / (xc * xc).sum(axis=1) * 1e4
P(f"mean daily slope={slope.mean():+.3f} bp per unit, t={tstat(slope):+.2f}")
cov = (xc * Rx).sum(axis=1) / N * 1e4
sd5 = x.std(axis=1)
for name, m in (("days with xs sd of f05 <= 1.5", sd5 <= 1.5), ("days with xs sd of f05 in (1.5, 3]", (sd5 > 1.5) & (sd5 <= 3)), ("days with xs sd of f05 > 3", sd5 > 3)):
    P(f"{name}: n={int(m.sum())} mean xs covariance(f05, label)={cov[m].mean():+.3f} bp, t={tstat(cov[m]):+.2f}; mean Spearman IC={ic[m].mean():+.5f}")

# ------------------------------------------------------------------ f08
x = X[:, :, 8]
P()
P("######## f08 ########")
P(" ".join(f"p{q}={np.percentile(x, q):+.3f}" for q in qs))
P(f"share of cells with |f08| > 3: {(np.abs(x) > 3).mean():.4f} (normal with sd 1: {2 * stats.norm.sf(3):.4f}); > 5: {(np.abs(x) > 5).mean():.5f}; > 8: {(np.abs(x) > 8).mean():.6f}")
big = np.abs(x) > 4
P(f"cells with |f08| > 4: {int(big.sum())}")
perday = big.sum(axis=1)
P("days by number of such cells: " + " ".join(f"{c}:{int((perday == c).sum())}" for c in range(0, int(perday.max()) + 1)))
tt, ii = np.where(big[1:-1])
tt = tt + 1
prev = x[tt - 1, ii]
nxt = x[tt + 1, ii]
cur = x[tt, ii]
P("what happens around a large value (same asset): mean |f08| the day before, on the day, the day after:")
P(f"  day-1: {np.abs(prev).mean():.3f}   day0: {np.abs(cur).mean():.3f}   day+1: {np.abs(nxt).mean():.3f}   (unconditional mean |f08| = {np.abs(x).mean():.3f})")
P(f"  share where the next day's value has the same sign: {(np.sign(nxt) == np.sign(cur)).mean():.3f}; mean of next/current ratio: {(nxt / cur).mean():+.3f}")
P(f"  share where the previous day's value has the same sign: {(np.sign(prev) == np.sign(cur)).mean():.3f}; mean of previous/current ratio: {(prev / cur).mean():+.3f}")
dx = x[1:] - 0.6 * x[:-1]
P(f"AR(1) innovation e[t] = f08[t] - 0.6*f08[t-1]: sd={dx.std():.4f} excess_kurtosis={stats.kurtosis(dx.ravel()):+.2f} max_abs={np.abs(dx).max():.2f}")
P("-- label (market-demeaned, bp) by signed bucket of f08 --")
edges = [-np.inf, -4, -2, -1, 0, 1, 2, 4, np.inf]
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (x > lo) & (x <= hi)
    lab = Rx[m] * 1e4
    P(f"({lo:+5.1f},{hi:+5.1f}] n={int(m.sum()):6d} mean_f08={x[m].mean():+7.3f} mean_label_bp={lab.mean():+7.2f} se_bp={lab.std(ddof=1) / np.sqrt(lab.size):.2f}")

# ------------------------------------------------------------------ f09
x = X[:, :, 9]
P()
P("######## f09 ########")
c = x.mean(axis=1)                 # common daily component
idio = x - c[:, None]
P(f"common component c[t] = cross-sectional mean of f09: mean={c.mean():+.4f} sd={c.std():.4f} min={c.min():+.3f} max={c.max():+.3f}")
P(f"idiosyncratic part f09 - c[t]: pooled sd={idio.std():.4f}; per-asset lag-1 autocorr (mean over assets)="
  f"{np.mean([np.corrcoef(idio[1:, i], idio[:-1, i])[0, 1] for i in range(N)]):+.4f}")
P("c[t] mean by 100-day block: " + " ".join(f"{c[i * 100:(i + 1) * 100].mean():+.2f}" for i in range(15)))
P("c[t] sd by 100-day block:   " + " ".join(f"{c[i * 100:(i + 1) * 100].std():.2f}" for i in range(15)))
cd = c - c.mean()
P("c[t] autocorrelation: " + " ".join(f"lag{l}={(cd[l:] * cd[:-l]).sum() / (cd * cd).sum():+.3f}" for l in (1, 2, 5, 10, 21, 42, 63, 126, 252)))
P(f"AR(1) with the lag-1 value would give: " + " ".join(f"lag{l}={((cd[1:] * cd[:-1]).sum() / (cd * cd).sum()) ** l:+.3f}" for l in (1, 2, 5, 10, 21, 42, 63, 126, 252)))
m = R.mean(axis=1)
xsd = R.std(axis=1)
P("-- relation of c[t] to the market (equal-weight return) and to cross-sectional dispersion --")
P(f"corr(c[t], market return realised over day t = mean fwd_returns[t-1]) = {np.corrcoef(c[1:], m[:-1])[0, 1]:+.4f}")
P(f"corr(c[t], next-day market return = mean fwd_returns[t])            = {np.corrcoef(c, m)[0, 1]:+.4f}  (se about {1 / np.sqrt(T):.4f})")
P(f"corr(c[t], |next-day market return|)                                = {np.corrcoef(c, np.abs(m))[0, 1]:+.4f}")
P(f"corr(c[t], next-day cross-sectional sd of returns)                  = {np.corrcoef(c, xsd)[0, 1]:+.4f}")
P(f"corr(c[t] - c[t-1], market return realised over day t)              = {np.corrcoef(np.diff(c), m[:-1])[0, 1]:+.4f}")
for L in (5, 21, 63):
    cm = np.array([m[t - L:t].sum() for t in range(L, T)])
    P(f"corr(c[t], sum of the last {L} realised market returns)             = {np.corrcoef(c[L:], cm)[0, 1]:+.4f}")
    cv = np.array([m[t - L:t].std() for t in range(L, T)])
    P(f"corr(c[t], sd of the last {L} realised market returns)              = {np.corrcoef(c[L:], cv)[0, 1]:+.4f}")
P("-- does the level of c[t] change how the other features rank the label? mean Spearman IC by tercile of c[t] --")
q1, q2 = np.percentile(c, [100 / 3, 200 / 3])
lo, mid, hi = c <= q1, (c > q1) & (c <= q2), c > q2
P(f"terciles of c[t]: low <= {q1:+.3f} < mid <= {q2:+.3f} < high; n = {int(lo.sum())}, {int(mid.sum())}, {int(hi.sum())}")
P("feat   IC_low(t)        IC_mid(t)        IC_high(t)       t_of_(high - low)")
RR = ranks(R)
for k in range(F):
    ic = rowcorr(ranks(X[:, :, k]), RR)
    a, b, d = ic[lo], ic[mid], ic[hi]
    tdiff = (d.mean() - a.mean()) / np.sqrt(d.var(ddof=1) / d.size + a.var(ddof=1) / a.size)
    P(f"f{k:02d} {a.mean():+.4f}({tstat(a):+5.1f}) {b.mean():+.4f}({tstat(b):+5.1f}) {d.mean():+.4f}({tstat(d):+5.1f}) {tdiff:+8.2f}")
P("-- same, by sign of c[t] - median and by sign of the 21-day change of c --")
P("feat   corr(IC[t], c[t])   t")
for k in range(F):
    ic = rowcorr(ranks(X[:, :, k]), RR)
    r = np.corrcoef(ic, c)[0, 1]
    P(f"f{k:02d} {r:+.4f} {r * np.sqrt(T - 2) / np.sqrt(1 - r * r):+.2f}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
