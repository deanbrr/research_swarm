"""scout.1 / s10: shape of the feature/label relation in the public dev file:
linearity by decile, U-shapes, pairwise interactions, scaling with asset volatility,
how the relation survives smoothing and ageing of a feature, and robustness of the
f09-common-component interaction.  Dependence is measured as daily cross-sectional IC or
as regression slopes in bp; no trading rule is scored.  Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s10_shape.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s10_shape.txt")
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
burst = X[:, :, 5].std(axis=1) > 3


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def ranks(a):
    return stats.rankdata(a, axis=1)


def tstat(v):
    v = np.asarray(v, dtype=float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(v.size))


def clustered(Acols, y):
    """OLS of y [T,N] on a list of [T,N] regressors; returns slopes and day-clustered t."""
    A = np.stack([c.ravel() for c in Acols], axis=1)
    b = np.linalg.solve(A.T @ A, A.T @ y.ravel())
    res = (y.ravel() - A @ b).reshape(T, N)
    S = np.stack([(c * res).sum(axis=1) for c in Acols], axis=1)
    Ai = np.linalg.inv(A.T @ A)
    V = Ai @ (S.T @ S) @ Ai
    return b, b / np.sqrt(np.diag(V))


RR = ranks(R)
P("== s10 shape of the feature / label relation (public dev split) ==")
P()
P("-- mean market-demeaned label (bp per day) by within-day decile of the feature (decile 1 = lowest 4 assets) --")
for k, days, nm in ((1, np.ones(T, bool), "all days"), (3, np.ones(T, bool), "all days"), (6, np.ones(T, bool), "all days"),
                    (5, ~burst, "non-burst days"), (5, burst, "burst days")):
    rk = ranks(X[:, :, k])[days]
    lab = Rx[days] * 1e4
    dec = np.ceil(rk / 4).astype(int)
    means = [lab[dec == d].mean() for d in range(1, 11)]
    ses = [lab[dec == d].std(ddof=1) / np.sqrt((dec == d).sum()) for d in range(1, 11)]
    P(f"f{k:02d} ({nm}, se about {np.mean(ses):.1f}): " + " ".join(f"{v:+.1f}" for v in means))

P()
P("-- U-shape scan: daily Spearman IC of |feature - cross-sectional median| with the (signed) label --")
P(" ".join(f"f{k:02d}:{rowcorr(ranks(np.abs(X[:, :, k] - np.median(X[:, :, k], axis=1, keepdims=True))), RR).mean():+.4f}"
           f"(t={tstat(rowcorr(ranks(np.abs(X[:, :, k] - np.median(X[:, :, k], axis=1, keepdims=True))), RR)):+.1f})" for k in range(F)))

P()
P("-- pairwise interaction scan: daily Spearman IC of z_a * z_b with the label (z = within-day z-score; f05 clipped at 3 sd) --")
Z = Xc / X.std(axis=1, keepdims=True)
Z = np.clip(Z, -3, 3)
tv = {}
for a in range(F):
    for b in range(a, F):
        ic = rowcorr(ranks(Z[:, :, a] * Z[:, :, b]), RR)
        tv[(a, b)] = (ic.mean(), tstat(ic))
ts = np.array([v[1] for v in tv.values()])
P(f"78 products (66 pairs and 12 squares): |t|>2: {int((np.abs(ts) > 2).sum())} (expected by chance {0.0455 * 78:.1f}); |t|>3: {int((np.abs(ts) > 3).sum())} (expected {0.0027 * 78:.2f}); "
  f"sd of the 78 t-values = {ts.std():.3f} (1.0 if nothing is there)")
top = sorted(tv.items(), key=lambda kv: -abs(kv[1][1]))[:6]
P("largest |t|: " + " ".join(f"f{a:02d}*f{b:02d}:IC={v[0]:+.4f}(t={v[1]:+.2f})" for (a, b), v in top))
P("products that involve two of the informative features: " + " ".join(
    f"f{a:02d}*f{b:02d}:t={tv[(a, b)][1]:+.2f}" for a, b in ((1, 3), (1, 5), (3, 5), (1, 6), (3, 6), (5, 6), (1, 1), (3, 3), (5, 5))))

P()
P("-- scaling with asset volatility: pooled regression of the market-demeaned label (bp) on the feature and on")
P("   feature x (v_i - 1), v_i = the asset's idiosyncratic volatility divided by the average over assets (day-clustered t) --")
m = R.mean(axis=1)
beta = np.array([np.cov(R[:, i], m)[0, 1] / m.var(ddof=1) for i in range(N)])
ivol = (R - np.outer(m, beta)).std(axis=0)
v = ivol / ivol.mean()
P(f"v_i ranges from {v.min():.3f} to {v.max():.3f}")
for k in (1, 3, 5):
    b, t = clustered([Xc[:, :, k], Xc[:, :, k] * (v - 1)[None, :]], Rx * 1e4)
    P(f"f{k:02d}: slope at average volatility={b[0]:+.3f} bp per unit (t={t[0]:+.2f}); extra slope per unit of v={b[1]:+.3f} (t={t[1]:+.2f}); "
      f"ratio extra/slope={b[1] / b[0]:+.2f} (1.00 = effect proportional to the asset's volatility, 0.00 = same in return units for every asset)")
P("   the same with a volatility known at the time: v_i[t] from the trailing 63 realised returns of the asset (days 63+)")
for k in (1, 3, 5):
    vt = np.full((T, N), np.nan)
    for t0 in range(63, T):
        s = Rx[t0 - 63:t0].std(axis=0)
        vt[t0] = s / s.mean()
    ok = slice(63, T)
    A1 = Xc[ok, :, k]
    A2 = Xc[ok, :, k] * (vt[ok] - 1)
    y = Rx[ok] * 1e4
    A = np.stack([A1.ravel(), A2.ravel()], axis=1)
    b = np.linalg.solve(A.T @ A, A.T @ y.ravel())
    res = (y.ravel() - A @ b).reshape(A1.shape)
    S = np.stack([(A1 * res).sum(axis=1), (A2 * res).sum(axis=1)], axis=1)
    Ai = np.linalg.inv(A.T @ A)
    V = Ai @ (S.T @ S) @ Ai
    P(f"f{k:02d}: slope={b[0]:+.3f} (t={b[0] / np.sqrt(V[0, 0]):+.2f}); extra slope per unit of trailing v={b[1]:+.3f} (t={b[1] / np.sqrt(V[1, 1]):+.2f}); ratio={b[1] / b[0]:+.2f}")

P()
P("-- smoothing: daily Spearman IC with the label of a causal exponential moving average of the feature --")
P("   ema[t] = a*x[t] + (1-a)*ema[t-1], a = 1 - 0.5**(1/h); h = half-life in days; h=0 is the raw feature")
HL = (0, 1, 2, 3, 5, 10, 21, 42)
P("feat  " + " ".join(f"h={h:<3d}        " for h in HL))
for k in (1, 3, 5, 6):
    row = []
    for h in HL:
        x = X[:, :, k]
        if h == 0:
            e = x
        else:
            a = 1 - 0.5 ** (1.0 / h)
            e = np.empty_like(x)
            e[0] = x[0]
            for t0 in range(1, T):
                e[t0] = a * x[t0] + (1 - a) * e[t0 - 1]
        ic = rowcorr(ranks(e), RR)
        row.append(f"{ic.mean():+.4f}(t={tstat(ic):+5.1f})")
    P(f"f{k:02d}  " + " ".join(row))
P("-- ageing: daily Spearman IC with the label of the feature observed L days earlier (feature[t-L] with fwd_returns[t]) --")
LG = (0, 1, 2, 3, 5, 10, 21, 42)
P("feat  " + " ".join(f"L={l:<3d}  " for l in LG))
for k in (1, 3, 5, 6):
    rk = ranks(X[:, :, k])
    P(f"f{k:02d}  " + " ".join(f"{rowcorr(rk[:T - l], RR[l:]).mean():+.4f}" for l in LG))
P("-- for comparison the feature's own cross-sectional rank autocorrelation at the same lags --")
for k in (1, 3, 5, 6):
    rk = ranks(X[:, :, k])
    P(f"f{k:02d}  " + " ".join(f"{(rowcorr(rk[:T - l], rk[l:]).mean() if l else 1.0):+.4f}" for l in LG))

P()
P("-- robustness of the interaction between f09's common component c[t] and the slopes of f01, f03, f06 --")
c = X[:, :, 9].mean(axis=1)
cz = (c - c.mean()) / c.std()
tz = (np.arange(T) - (T - 1) / 2) / (T / np.sqrt(12))          # time, mean 0 sd 1
late = (np.arange(T) >= 1250).astype(float)
late = late - late.mean()
P("pooled regression of the market-demeaned label (bp) on x, x*c, x*time [and x*late], c and time standardised; day-clustered t")
for k in (1, 3, 6):
    xk = Xc[:, :, k]
    b1, t1 = clustered([xk, xk * cz[:, None]], Rx * 1e4)
    b2, t2 = clustered([xk, xk * cz[:, None], xk * tz[:, None]], Rx * 1e4)
    b3, t3 = clustered([xk, xk * cz[:, None], xk * late[:, None]], Rx * 1e4)
    b4, t4 = clustered([xk, xk * tz[:, None]], Rx * 1e4)
    P(f"f{k:02d}: x*c alone: {b1[1]:+.3f} (t={t1[1]:+.2f}) | with x*time: x*c {b2[1]:+.3f} (t={t2[1]:+.2f}), x*time {b2[2]:+.3f} (t={t2[2]:+.2f}) | "
      f"with x*late(days>=1250): x*c {b3[1]:+.3f} (t={t3[1]:+.2f}), x*late {b3[2]:+.3f} (t={t3[2]:+.2f}) | x*time alone: {b4[1]:+.3f} (t={t4[1]:+.2f})")
P("the interaction estimated separately in each half of the period:")
for k in (1, 3, 6):
    out = []
    for a, b in ((0, 750), (750, 1500)):
        xk = Xc[a:b, :, k]
        cc = cz[a:b]
        A1, A2 = xk, xk * cc[:, None]
        A = np.stack([A1.ravel(), A2.ravel()], axis=1)
        y = Rx[a:b] * 1e4
        bb = np.linalg.solve(A.T @ A, A.T @ y.ravel())
        res = (y.ravel() - A @ bb).reshape(A1.shape)
        S = np.stack([(A1 * res).sum(axis=1), (A2 * res).sum(axis=1)], axis=1)
        Ai = np.linalg.inv(A.T @ A)
        V = Ai @ (S.T @ S) @ Ai
        out.append(f"days {a}-{b - 1}: x*c {bb[1]:+.3f} (t={bb[1] / np.sqrt(V[1, 1]):+.2f})")
    P(f"f{k:02d}: " + " | ".join(out))
P("placebo for this test: the same x*c regression with c[t] replaced by the cross-sectional mean of each other feature (standardised):")
for k in (1, 3, 6):
    xk = Xc[:, :, k]
    row = []
    for j in range(F):
        s = X[:, :, j].mean(axis=1)
        s = (s - s.mean()) / s.std()
        b, t = clustered([xk, xk * s[:, None]], Rx * 1e4)
        row.append(f"f{j:02d}:{t[1]:+.2f}")
    P(f"f{k:02d} slope x state, t by state: " + " ".join(row))

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
