"""scout.1 / s13: remaining checks on the public dev file: storage precision of the features,
ties within a day, tails of the label once each asset is standardised, whether day-level feature
means say anything about the market label, f09's common component against market volatility,
and whether per-asset feature dispersion is tied to asset volatility.  Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s13_misc.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s13_misc.txt")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


z = np.load(DATA, allow_pickle=False)
X32 = z["features"]
R32 = z["fwd_returns"]
X = X32.astype(np.float64)
R = R32.astype(np.float64)
T, N, F = X.shape
Rx = R - R.mean(axis=1, keepdims=True)
mk = R.mean(axis=1)

P("== s13 remaining checks (public dev split) ==")
P()
P("-- storage precision --")
for k in range(F):
    same16 = bool(np.array_equal(X32[:, :, k].astype(np.float16).astype(np.float32), X32[:, :, k]))
    P(f"f{k:02d}: every value survives a round trip through float16 unchanged: {same16}")
P(f"fwd_returns: every value survives a round trip through float16 unchanged: {bool(np.array_equal(R32.astype(np.float16).astype(np.float32), R32))}")
P("float16 carries 11 significant bits: the spacing between representable values is 0.00049 near 0.5-1, 0.00098 near 1-2, 0.0020 near 2-4, 0.031 near 32-64")

P()
P("-- ties within a day (two assets with exactly the same feature value on the same day) --")
for k in range(F):
    nt = 0
    dt = 0
    for t in range(T):
        u = np.unique(X32[t, :, k]).size
        nt += N - u
        dt += u < N
    P(f"f{k:02d}: tied values={nt} in {T * N} cells; days with at least one tie={dt} of {T}")

P()
P("-- tails of the label once each asset is standardised by its own full-sample sd --")
Zr = (R - R.mean(axis=0)) / R.std(axis=0)
P(f"pooled excess kurtosis of standardised returns={stats.kurtosis(Zr.ravel()):+.3f}; skew={stats.skew(Zr.ravel()):+.3f}")
for kk in (3, 4, 5, 6):
    P(f"|z| > {kk}: observed={int((np.abs(Zr) > kk).sum())} expected_if_normal={2 * stats.norm.sf(kk) * Zr.size:.2f}")
Zx = Rx / Rx.std(axis=0)
P(f"market-demeaned and standardised: excess kurtosis={stats.kurtosis(Zx.ravel()):+.3f}; |z|>4: {int((np.abs(Zx) > 4).sum())} (normal {2 * stats.norm.sf(4) * Zx.size:.1f}); |z|>5: {int((np.abs(Zx) > 5).sum())}")
df_, loc_, sc_ = stats.t.fit(Zx.ravel(), floc=0)
P(f"Student-t fitted to the market-demeaned standardised label: degrees of freedom={df_:.2f} scale={sc_:.3f}")
big = np.abs(Zx) > 4
P(f"days by number of |z|>4 cells: " + " ".join(f"{c}:{int((big.sum(axis=1) == c).sum())}" for c in range(0, int(big.sum(axis=1).max()) + 1)) +
  f"; per asset: min={int(big.sum(axis=0).min())} max={int(big.sum(axis=0).max())}")
P(f"market label: excess kurtosis={stats.kurtosis(mk):+.3f}; largest |z|={np.abs((mk - mk.mean()) / mk.std()).max():.2f}")

P()
P("-- do day-level feature means say anything about the market (equal-weight) label of that day? --")
P("corr(cross-sectional mean of feature[t], market label[t]); se about 0.026")
P(" ".join(f"f{k:02d}:{np.corrcoef(X[:, :, k].mean(axis=1), mk)[0, 1]:+.3f}" for k in range(F)))
burst = X[:, :, 5].std(axis=1) > 3
m5 = X[:, :, 5].mean(axis=1)
P(f"f05 on burst days only: corr(mean f05, market label)={np.corrcoef(m5[burst], mk[burst])[0, 1]:+.3f} (n={int(burst.sum())}, se about {1 / np.sqrt(burst.sum()):.3f}); "
  f"slope={np.polyfit(m5[burst], mk[burst] * 1e4, 1)[0]:+.2f} bp per unit of mean f05")
P("corr(cross-sectional mean of feature[t], |market label[t]|):")
P(" ".join(f"f{k:02d}:{np.corrcoef(X[:, :, k].mean(axis=1), np.abs(mk))[0, 1]:+.3f}" for k in range(F)))

P()
P("-- f09's common component c[t] against the size of the market move --")
c = X[:, :, 9].mean(axis=1)
qe = np.percentile(c, [20, 40, 60, 80])
g = np.digitize(c, qe)
P("sd of the market label by quintile of c[t]: " + " ".join(f"q{j + 1}={mk[g == j].std():.5f}" for j in range(5)))
P("mean cross-sectional sd of the label by quintile of c[t]: " + " ".join(f"q{j + 1}={R.std(axis=1)[g == j].mean():.5f}" for j in range(5)))
lev = stats.levene(*[mk[g == j] for j in range(5)])
P(f"Levene test for equal market variance across the quintiles: statistic={lev.statistic:.2f} p={lev.pvalue:.3f}")
P("c[t] distribution: " + " ".join(f"p{q}={np.percentile(c, q):+.2f}" for q in (1, 5, 25, 50, 75, 95, 99)) +
  f"; skew={stats.skew(c):+.2f} excess kurtosis={stats.kurtosis(c):+.2f}")
dc = np.diff(c)
P(f"daily change of c: sd={dc.std():.3f} excess kurtosis={stats.kurtosis(dc):+.2f} largest |change|={np.abs(dc).max():.2f}")
for h in (5, 21, 63):
    a = 1 - 0.5 ** (1.0 / h)
    e = np.empty(T)
    e[0] = c[0]
    for t in range(1, T):
        e[t] = a * c[t] + (1 - a) * e[t - 1]
    P(f"EMA of c with half-life {h}: sd={e.std():.3f} min={e.min():+.2f} max={e.max():+.2f}; share of days above +0.5: {(e > 0.5).mean():.3f}; below -0.5: {(e < -0.5).mean():.3f}")

P()
P("-- per-asset dispersion of each feature against the asset's return volatility (Spearman over 40 assets), by half --")
vol1, vol2 = R[:750].std(axis=0), R[750:].std(axis=0)
for k in range(F):
    s1, s2 = X[:750, :, k].std(axis=0), X[750:, :, k].std(axis=0)
    P(f"f{k:02d}: corr(sd of feature in days 0-749, vol)={stats.spearmanr(s1, vol1 + vol2)[0]:+.3f}; in days 750-1499={stats.spearmanr(s2, vol1 + vol2)[0]:+.3f}; "
      f"corr(sd in first half, sd in second half)={stats.spearmanr(s1, s2)[0]:+.3f}")
P(f"reference sd under independence: {1 / np.sqrt(N - 1):.3f}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
