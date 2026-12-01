"""scout.1 / s14: shape-free scans of the public dev file for any further relation to the label:
(1) single features, by within-day decile; (2) all 66 pairs, by 3x3 within-day terciles;
(3) changes of features; (4) feature x the asset's own recent return.
The scans are run on the label after the linear effect of all 12 features is removed, so that
only non-linear structure can show up.  No trading rule is scored.  Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s14_scans.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s14_scans.txt")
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
Xc = X - X.mean(axis=1, keepdims=True)
lab = Rx * 1e4


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def ranks(a):
    return stats.rankdata(a, axis=1)


def tstat(v):
    v = np.asarray(v, dtype=float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(v.size))


def wald(S):
    """S [T, m]: daily vectors with mean zero under the null. Wald statistic of the mean, dropping the last column."""
    S = S[:, :-1]
    mu = S.mean(axis=0)
    V = np.cov(S.T) / S.shape[0]
    w = float(mu @ np.linalg.solve(V, mu))
    return w, S.shape[1], float(stats.chi2.sf(w, S.shape[1]))


A = Xc.reshape(T * N, F)
b = np.linalg.solve(A.T @ A, A.T @ lab.ravel())
res = lab - (A @ b).reshape(T, N)
res = res - res.mean(axis=1, keepdims=True)
RK = [ranks(X[:, :, k]) for k in range(F)]
RRES = ranks(res)

P("== s14 shape-free scans for further structure (public dev split) ==")
P("residual label = market-demeaned label minus the pooled linear fit on all 12 features (bp)")
P()
P("-- (1) single features: daily sum of the residual label within each within-day decile of the feature; Wald test that all decile means are zero --")
P("feat   chi2(9 df)   p        decile means of the residual label (bp)")
for k in range(F):
    dec = np.minimum((RK[k] - 1) // (N / 10), 9).astype(int)
    S = np.stack([np.where(dec == d, res, 0.0).sum(axis=1) / (N / 10) for d in range(10)], axis=1)
    w, df, p = wald(S)
    P(f"f{k:02d} {w:10.2f} {p:9.4f}   " + " ".join(f"{v:+.1f}" for v in S.mean(axis=0)))
P("the same on the plain market-demeaned label (linear effects left in), chi2 and p only:")
row = []
for k in range(F):
    dec = np.minimum((RK[k] - 1) // (N / 10), 9).astype(int)
    S = np.stack([np.where(dec == d, lab, 0.0).sum(axis=1) / (N / 10) for d in range(10)], axis=1)
    w, df, p = wald(S)
    row.append(f"f{k:02d}:{w:.1f}(p={p:.3g})")
P(" ".join(row))

P()
P("-- (2) pairs: daily sum of the residual label within each of the 3x3 within-day tercile cells; Wald test (8 df) --")
ter = [np.minimum((RK[k] - 1) // (N / 3), 2).astype(int) for k in range(F)]
out = []
for a in range(F):
    for c in range(a + 1, F):
        cell = ter[a] * 3 + ter[c]
        S = np.stack([np.where(cell == j, res, 0.0).sum(axis=1) for j in range(9)], axis=1)
        w, df, p = wald(S)
        out.append((p, w, a, c))
out.sort()
ps = np.array([o[0] for o in out])
P(f"66 pairs: p<0.05: {int((ps < 0.05).sum())} (expected by chance 3.3); p<0.01: {int((ps < 0.01).sum())} (expected 0.66); p<0.05/66: {int((ps < 0.05 / 66).sum())}")
P("smallest p-values: " + " ".join(f"f{a:02d},f{c:02d}:chi2={w:.1f},p={p:.2g}" for p, w, a, c in out[:8]))
P("Kolmogorov-Smirnov test of the other 65 p-values against uniform: "
  f"statistic={stats.kstest(ps[1:], 'uniform').statistic:.3f} p={stats.kstest(ps[1:], 'uniform').pvalue:.3f}")

P()
P("-- (3) changes of features: daily Spearman IC of feature[t] - feature[t-d] with the residual label and with the plain label --")
P("feat    d=1 residual(t)   d=1 plain(t)    d=5 residual(t)   d=5 plain(t)    d=21 residual(t)")
RR = ranks(R)
for k in range(F):
    row = []
    for d, kinds in ((1, ("res", "plain")), (5, ("res", "plain")), (21, ("res",))):
        dx = X[d:, :, k] - X[:-d, :, k]
        rdx = ranks(dx)
        for kind in kinds:
            ic = rowcorr(rdx, (RRES if kind == "res" else RR)[d:])
            row.append(f"{ic.mean():+.4f}({tstat(ic):+5.2f})")
    P(f"f{k:02d}  " + "  ".join(row))

P()
P("-- (4) feature x the asset's own recent realised return: daily Spearman IC of z_k[t] * (sum of the last d market-demeaned returns) with the residual label --")
Z = np.clip(Xc / X.std(axis=1, keepdims=True), -3, 3)
tv = []
for d in (1, 5, 21):
    pr = np.zeros((T - d, N))
    for j in range(d):
        pr += Rx[j:T - d + j]
    pr = pr / pr.std(axis=1, keepdims=True)
    row = []
    for k in range(F):
        ic = rowcorr(ranks(Z[d:, :, k] * pr), RRES[d:])
        row.append(f"f{k:02d}:{tstat(ic):+.2f}")
        tv.append(tstat(ic))
    P(f"past {d:2d}-day return, t by feature: " + " ".join(row))
tv = np.array(tv)
P(f"36 tests: |t|>2: {int((np.abs(tv) > 2).sum())} (expected by chance 1.6); largest |t|={np.abs(tv).max():.2f}")

P()
P("-- (5) does any feature rank the SIZE of the next move? daily Spearman IC of the feature and of |feature - median| with |residual label| --")
ares = ranks(np.abs(res))
row1, row2 = [], []
for k in range(F):
    row1.append(f"f{k:02d}:{tstat(rowcorr(RK[k], ares)):+.2f}")
    row2.append(f"f{k:02d}:{tstat(rowcorr(ranks(np.abs(X[:, :, k] - np.median(X[:, :, k], axis=1, keepdims=True))), ares)):+.2f}")
P("feature vs |residual|, t:            " + " ".join(row1))
P("|feature - median| vs |residual|, t: " + " ".join(row2))
P("after dividing the residual by the asset's own full-sample sd (removes the fixed volatility differences between assets):")
sres = res / res.std(axis=0)
asr = ranks(np.abs(sres))
row1, row2 = [], []
for k in range(F):
    row1.append(f"f{k:02d}:{tstat(rowcorr(RK[k], asr)):+.2f}")
    row2.append(f"f{k:02d}:{tstat(rowcorr(ranks(np.abs(X[:, :, k] - np.median(X[:, :, k], axis=1, keepdims=True))), asr)):+.2f}")
P("feature vs |standardised residual|, t:            " + " ".join(row1))
P("|feature - median| vs |standardised residual|, t: " + " ".join(row2))

P()
P("-- (6) does the relation of a feature to the label vary over time more than noise allows? --")
P("daily Spearman IC with the plain label; chi2 = sum over blocks of ((block mean IC - overall mean IC) / se)^2 on (blocks - 1) df")
P("signal    blocks_of_25d(59 df)   blocks_of_50d(29 df)   blocks_of_125d(11 df)   blocks_of_250d(5 df)      [chi2 (p)]")
sigs = [(f"f{k:02d}", rowcorr(RK[k], RR)) for k in range(F)] + [("f07*f10", rowcorr(ranks(X[:, :, 7] * X[:, :, 10]), RR))]
pmin = []
for nm, ic in sigs:
    row = []
    for L in (25, 50, 125, 250):
        nb = T // L
        bm = ic[:nb * L].reshape(nb, L).mean(axis=1)
        se = ic.std(ddof=1) / np.sqrt(L)
        chi = (((bm - ic.mean()) / se) ** 2).sum()
        p = stats.chi2.sf(chi, nb - 1)
        row.append(f"{chi:6.1f} (p={p:.3f})")
        pmin.append(p)
    P(f"{nm:8s}  " + "      ".join(row))
pmin = np.array(pmin)
P(f"52 tests (dependent across block sizes): p<0.05: {int((pmin < 0.05).sum())} (expected by chance 2.6); smallest p={pmin.min():.4f}")

P()
P("-- (7) does the relation of a feature to the label differ between assets? --")
P("per-asset time-series slope of the market-demeaned label on the feature, divided by each asset's own residual sd (so that fixed")
P("volatility differences do not count); chi2 of the 40 standardised slopes around their precision-weighted mean, 39 df")
vol_i = res.std(axis=0)
row = []
pv = []
for nm, xx in [(f"f{k:02d}", Xc[:, :, k]) for k in range(F)] + [("f07*f10", X[:, :, 7] * X[:, :, 10] - (X[:, :, 7] * X[:, :, 10]).mean(axis=1, keepdims=True))]:
    sl = np.empty(N)
    se = np.empty(N)
    for i in range(N):
        xi = xx[:, i]
        yi = lab[:, i] / vol_i[i]
        sl[i] = (xi * yi).sum() / (xi * xi).sum()
        se[i] = np.sqrt(((yi - sl[i] * xi) ** 2).sum() / (T - 1) / (xi * xi).sum())
    wm = np.average(sl, weights=1 / se ** 2)
    chi = (((sl - wm) / se) ** 2).sum()
    p = stats.chi2.sf(chi, N - 1)
    pv.append(p)
    row.append(f"{nm}:{chi:.1f}(p={p:.3f})")
P(" ".join(row))
pv = np.array(pv)
P(f"13 tests: p<0.05: {int((pv < 0.05).sum())} (expected by chance 0.65); smallest p={pv.min():.4f}")
P("the same test on first-half slopes against second-half slopes: correlation across the 40 assets of the standardised slope in days 0-749 and in days 750-1499")
row = []
for nm, xx in [(f"f{k:02d}", Xc[:, :, k]) for k in range(F)] + [("f07*f10", X[:, :, 7] * X[:, :, 10] - (X[:, :, 7] * X[:, :, 10]).mean(axis=1, keepdims=True))]:
    s1 = np.array([(xx[:750, i] * lab[:750, i]).sum() / (xx[:750, i] ** 2).sum() / vol_i[i] for i in range(N)])
    s2 = np.array([(xx[750:, i] * lab[750:, i]).sum() / (xx[750:, i] ** 2).sum() / vol_i[i] for i in range(N)])
    row.append(f"{nm}:{np.corrcoef(s1, s2)[0, 1]:+.2f}")
P(" ".join(row) + f"   (sd under no asset-specific slope: {1 / np.sqrt(N - 1):.2f})")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
