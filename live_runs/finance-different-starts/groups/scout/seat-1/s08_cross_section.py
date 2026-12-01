"""scout.1 / s08: dependence across units in the public dev file: correlation structure of
asset returns (market factor, further factors, clusters, betas), dependence between features,
joint (partial) relation of the features to the label, heteroskedasticity across assets.
Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s08_cross_section.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s08_cross_section.txt")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


z = np.load(DATA, allow_pickle=False)
X = z["features"].astype(np.float64)
R = z["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rx = R - R.mean(axis=1, keepdims=True)


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def ranks(a):
    return stats.rankdata(a, axis=1)


def tstat(v):
    v = np.asarray(v, dtype=float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(v.size))


P("== s08 dependence across assets and across features (public dev split) ==")
P()
P("-- asset returns: correlation matrix of the 40 assets over 1500 days --")
C = np.corrcoef(R.T)
off = C[np.triu_indices(N, 1)]
P(f"pairwise correlations (780 pairs): mean={off.mean():+.4f} sd={off.std():.4f} min={off.min():+.4f} p05={np.percentile(off, 5):+.4f} "
  f"p50={np.median(off):+.4f} p95={np.percentile(off, 95):+.4f} max={off.max():+.4f}")
P(f"sampling sd of one correlation of this size over 1500 days: about {(1 - off.mean() ** 2) / np.sqrt(T):.4f}")
ev = np.sort(np.linalg.eigvalsh(C))[::-1]
P("largest eigenvalues of the correlation matrix: " + " ".join(f"{v:.3f}" for v in ev[:8]))
P(f"share of variance: PC1={ev[0] / N:.4f} PC2={ev[1] / N:.4f} PC3={ev[2] / N:.4f}; Marchenko-Pastur upper edge for pure noise with N/T={N / T:.4f}: {(1 + np.sqrt(N / T)) ** 2:.3f}")
m = R.mean(axis=1)
beta = np.array([np.cov(R[:, i], m)[0, 1] / m.var(ddof=1) for i in range(N)])
P(f"beta to the equal-weight market: min={beta.min():.3f} p25={np.percentile(beta, 25):.3f} median={np.median(beta):.3f} p75={np.percentile(beta, 75):.3f} max={beta.max():.3f} sd={beta.std():.3f}")
bh = np.array([[np.cov(R[a:b, i], m[a:b])[0, 1] / m[a:b].var(ddof=1) for i in range(N)] for a, b in ((0, 750), (750, 1500))])
P(f"correlation across assets of beta estimated on days 0-749 and on days 750-1499: {np.corrcoef(bh[0], bh[1])[0, 1]:+.4f}")
vol = R.std(axis=0)
P(f"correlation across assets between beta and total volatility: {np.corrcoef(beta, vol)[0, 1]:+.4f}")
res = R - np.outer(m, beta)
ivol = res.std(axis=0)
P(f"residual (idiosyncratic) daily volatility after the market: min={ivol.min():.5f} median={np.median(ivol):.5f} max={ivol.max():.5f}")
Cr = np.corrcoef(res.T)
offr = Cr[np.triu_indices(N, 1)]
P(f"pairwise correlations of market residuals: mean={offr.mean():+.4f} sd={offr.std():.4f} min={offr.min():+.4f} max={offr.max():+.4f} "
  f"(pure-noise sd about {1 / np.sqrt(T):.4f}; mean forced to about {-1 / (N - 1):+.4f} by removing the market)")
evr = np.sort(np.linalg.eigvalsh(Cr))[::-1]
P("largest eigenvalues of the residual correlation matrix: " + " ".join(f"{v:.3f}" for v in evr[:6]) +
  f"  (Marchenko-Pastur upper edge {(1 + np.sqrt(N / T)) ** 2:.3f})")
big = np.argwhere(np.triu(np.abs(Cr) > 4 / np.sqrt(T), 1))
P(f"asset pairs with |residual correlation| > {4 / np.sqrt(T):.3f} (4 sd): {len(big)}; pairs: " +
  " ".join(f"A{i:02d}-A{j:02d}:{Cr[i, j]:+.3f}" for i, j in big[:20]))
P("-- lead-lag across assets: does one asset's return lead another's? --")
Z = (R - R.mean(axis=0)) / R.std(axis=0)
LL = Z[:-1].T @ Z[1:] / (T - 1)            # LL[i, j] = corr(r_i[t], r_j[t+1])
P(f"lag-1 cross-correlations corr(r_i[t], r_j[t+1]) over all 1600 ordered pairs: mean={LL.mean():+.4f} sd={LL.std():.4f} max_abs={np.abs(LL).max():.4f} "
  f"(pure-noise sd {1 / np.sqrt(T):.4f}; expected max |.| of 1600 about {stats.norm.isf(0.5 / 1600) / np.sqrt(T):.4f})")
P(f"corr(market[t], market[t+1]) = {np.corrcoef(m[:-1], m[1:])[0, 1]:+.4f}")
Zx_ = R - R.mean(axis=1, keepdims=True)
Zx_ = (Zx_ - Zx_.mean(axis=0)) / Zx_.std(axis=0)
LLx = Zx_[:-1].T @ Zx_[1:] / (T - 1)
P(f"the same on market-demeaned returns: mean={LLx.mean():+.4f} sd={LLx.std():.4f} max_abs={np.abs(LLx).max():.4f}; "
  f"number of the 1600 with |.| > {3 / np.sqrt(T):.4f} (3 sd): {int((np.abs(LLx) > 3 / np.sqrt(T)).sum())} (expected by chance {1600 * 0.0027:.1f})")
h1 = Zx_[:749].T @ Zx_[1:750] / 749
h2 = Zx_[750:-1].T @ Zx_[751:] / 749
top = np.dstack(np.unravel_index(np.argsort(-np.abs(LLx).ravel())[:6], LLx.shape))[0]
P("six largest |lag-1 cross-correlations| (leader -> follower: full period; days 0-749; days 750-1499): " + " ".join(
    f"A{i:02d}->A{j:02d}:{LLx[i, j]:+.3f};{h1[i, j]:+.3f};{h2[i, j]:+.3f}" for i, j in top))
P(f"correlation across the 1600 ordered pairs between the lag-1 cross-correlation in days 0-749 and in days 750-1499: {np.corrcoef(h1.ravel(), h2.ravel())[0, 1]:+.4f} "
  f"(sd under no lead-lag structure {1 / np.sqrt(1600):.4f})")

P()
P("-- features: mean over days of the cross-sectional Pearson correlation between pairs of features --")
FC = np.eye(F)
FT = np.zeros((F, F))
for a in range(F):
    for b in range(a + 1, F):
        c = rowcorr(X[:, :, a], X[:, :, b])
        FC[a, b] = FC[b, a] = c.mean()
        # the daily correlations are autocorrelated when both features are persistent: block the days
        blocks = c[: (T // 50) * 50].reshape(-1, 50).mean(axis=1)
        FT[a, b] = FT[b, a] = blocks.mean() / (blocks.std(ddof=1) / np.sqrt(blocks.size))
P("      " + " ".join(f"  f{b:02d} " for b in range(F)))
for a in range(F):
    P(f"f{a:02d}   " + " ".join(f"{FC[a, b]:+.3f}" for b in range(F)))
offf = FC[np.triu_indices(F, 1)]
ia, ib = np.triu_indices(F, 1)
order = np.argsort(-np.abs(offf))
P("largest |mean cross-sectional correlation| pairs (t from 30 blocks of 50 days): " + " ".join(
    f"f{ia[j]:02d}-f{ib[j]:02d}:{offf[j]:+.4f}(t={FT[ia[j], ib[j]]:+.1f})" for j in order[:6]))
P("-- features: correlation between pairs of time series of cross-sectional means --")
M = X.mean(axis=1)
CM = np.corrcoef(M.T)
offm = CM[np.triu_indices(F, 1)]
order = np.argsort(-np.abs(offm))
P("largest |corr| pairs of cross-sectional means: " + " ".join(f"f{ia[j]:02d}-f{ib[j]:02d}:{offm[j]:+.3f}" for j in order[:6]))

P()
P("-- joint relation to the label: pooled regression of the market-demeaned label (bp) on all 12 cross-sectionally demeaned features --")
Xc = X - X.mean(axis=1, keepdims=True)
A = Xc.reshape(T * N, F)
y = Rx.ravel() * 1e4
bfull, *_ = np.linalg.lstsq(A, y, rcond=None)
resid = (y - A @ bfull).reshape(T, N)
G = np.zeros((F, F))
S = np.einsum("tnf,tn->tf", Xc, resid)       # per-day score
G = S.T @ S
Ai = np.linalg.inv(A.T @ A)
V = Ai @ G @ Ai
se = np.sqrt(np.diag(V))
P("feat   slope_bp_per_unit   day_clustered_se   t      sd_of_feature_xs   bp_per_one_xs_sd")
for k in range(F):
    sdk = Xc[:, :, k].std()
    P(f"f{k:02d} {bfull[k]:+17.3f} {se[k]:18.3f} {bfull[k] / se[k]:+7.2f} {sdk:14.3f} {bfull[k] * sdk:+16.2f}")
r2 = 1 - (resid ** 2).sum() / (y ** 2).sum()
P(f"in-sample R2 of the 12-feature pooled regression on the market-demeaned label: {r2:.5f}; sd of fitted part={np.std(A @ bfull):.2f} bp; sd of label={y.std():.2f} bp")
fit = (A @ bfull).reshape(T, N)
icf = rowcorr(ranks(fit), ranks(R))
P(f"daily Spearman IC of the in-sample fitted combination with the label: mean={icf.mean():+.4f} t={tstat(icf):+.2f}")
P("-- the same regression fitted separately on each third of the period (slopes in bp per unit) --")
P("feat   days0-499   days500-999   days1000-1499")
bs = []
for a, b in ((0, 500), (500, 1000), (1000, 1500)):
    bb, *_ = np.linalg.lstsq(Xc[a:b].reshape(-1, F), Rx[a:b].ravel() * 1e4, rcond=None)
    bs.append(bb)
for k in range(F):
    P(f"f{k:02d} " + " ".join(f"{bs[j][k]:+11.3f}" for j in range(3)))

P()
P("-- heteroskedasticity across assets: does a feature move the label in return units or in units of the asset's own volatility? --")
P("per-asset time-series slope of the market-demeaned label on the feature (bp per unit), then across the 40 assets:")
for k in (1, 3, 5, 6):
    sl = np.array([(Xc[:, i, k] * Rx[:, i]).sum() / (Xc[:, i, k] ** 2).sum() * 1e4 for i in range(N)])
    sse = np.array([np.sqrt(((Rx[:, i] * 1e4 - sl[i] * Xc[:, i, k]) ** 2).sum() / (T - 1) / (Xc[:, i, k] ** 2).sum()) for i in range(N)])
    chi = (((sl - np.average(sl, weights=1 / sse ** 2)) / sse) ** 2).sum()
    r = stats.spearmanr(sl, ivol)[0]
    P(f"f{k:02d}: mean slope={sl.mean():+.3f} sd across assets={sl.std():.3f} mean se={sse.mean():.3f}; chi2 for equal slopes={chi:.1f} on {N - 1} df (p={stats.chi2.sf(chi, N - 1):.3f}); "
      f"Spearman corr(slope, idiosyncratic vol)={r:+.3f} (p={stats.spearmanr(sl, ivol)[1]:.3f})")
P("daily Spearman IC of feature with the label divided by the asset's full-sample idiosyncratic volatility (vs plain label):")
Rs = Rx / ivol
for k in (1, 3, 5, 6):
    a = rowcorr(ranks(X[:, :, k]), ranks(Rs))
    b = rowcorr(ranks(X[:, :, k]), ranks(R))
    P(f"f{k:02d}: IC with vol-scaled label={a.mean():+.5f} (t={tstat(a):+.2f}); IC with plain label={b.mean():+.5f} (t={tstat(b):+.2f})")
P("relation between each feature's per-asset time mean and the asset's volatility / mean return across the 40 assets (Spearman):")
mu = Rx.mean(axis=0)
for k in range(F):
    fm = X[:, :, k].mean(axis=0)
    P(f"f{k:02d}: corr(asset mean of feature, asset vol)={stats.spearmanr(fm, vol)[0]:+.3f}; corr(asset mean of feature, asset mean demeaned return)={stats.spearmanr(fm, mu)[0]:+.3f}; "
      f"corr(asset sd of feature, asset vol)={stats.spearmanr(X[:, :, k].std(axis=0), vol)[0]:+.3f}")
P(f"reference: with 40 assets a Spearman correlation has sd {1 / np.sqrt(N - 1):.3f} under independence")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
