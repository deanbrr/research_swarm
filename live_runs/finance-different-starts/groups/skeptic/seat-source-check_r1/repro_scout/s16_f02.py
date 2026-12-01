"""scout.1 / s16: a closer look at f02, the one feature without a mean relation to the label
whose relation varies across time blocks and across assets more than noise allows in s14.
Exploratory.  Dependence is measured as daily cross-sectional IC or regression slopes in bp;
no trading rule is scored.  Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s16_f02.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s16_f02.txt")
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


RR = ranks(R)
x = Xc[:, :, 2]
ic = rowcorr(ranks(X[:, :, 2]), RR)
P("== s16 a closer look at f02 (public dev split) ==")
P()
P(f"mean daily IC of f02 with the label: {ic.mean():+.5f} (t={tstat(ic):+.2f})")
P("by 125-day window: " + " ".join(f"{ic[e - 125:e].mean():+.3f}" for e in range(125, T + 1, 125)) + f"   (se of each about {0.16 / np.sqrt(125):.3f})")
P("by 250-day block:  " + " ".join(f"{ic[i * 250:(i + 1) * 250].mean():+.3f}(t={tstat(ic[i * 250:(i + 1) * 250]):+.1f})" for i in range(6)))
P("-- per-asset time-series slope of the label on f02, as t-values, full period --")
vol_i = Rx.std(axis=0) * 1e4
tv = np.empty(N)
tv1 = np.empty(N)
tv2 = np.empty(N)
for i in range(N):
    for arr, sl in ((tv, slice(0, T)), (tv1, slice(0, 750)), (tv2, slice(750, T))):
        xi, yi = x[sl, i], lab[sl, i]
        b = (xi * yi).sum() / (xi * xi).sum()
        se = np.sqrt(((yi - b * xi) ** 2).sum() / (xi.size - 1) / (xi * xi).sum())
        arr[i] = b / se
P("t by asset A00..A39: " + " ".join(f"{v:+.1f}" for v in tv))
P(f"sum of t^2 = {(tv ** 2).sum():.1f} on 40 df (p={stats.chi2.sf((tv ** 2).sum(), N):.4f}); number with |t|>2: {int((np.abs(tv) > 2).sum())} (expected 1.8); largest |t|={np.abs(tv).max():.2f}")
P(f"correlation across assets of the t-values in days 0-749 and in days 750-1499: {np.corrcoef(tv1, tv2)[0, 1]:+.3f} (sd under no asset-specific slope 0.160)")
m = R.mean(axis=1)
beta = np.array([np.cov(R[:, i], m)[0, 1] / m.var(ddof=1) for i in range(N)])
ivol = (R - np.outer(m, beta)).std(axis=0)
P(f"Spearman correlation across assets of the t-value with: idiosyncratic vol {stats.spearmanr(tv, ivol)[0]:+.3f}; beta {stats.spearmanr(tv, beta)[0]:+.3f}; "
  f"asset index {stats.spearmanr(tv, np.arange(N))[0]:+.3f}; mean of f02 for the asset {stats.spearmanr(tv, X[:, :, 2].mean(axis=0))[0]:+.3f}")
P("-- does the slope on f02 depend on another feature of the same asset on the same day? pooled regression label ~ f02 + f02*z_k, t of the interaction (day-clustered) --")
Z = np.clip(Xc / X.std(axis=1, keepdims=True), -3, 3)
row = []
for k in range(F):
    if k == 2:
        continue
    A1, A2 = x, x * Z[:, :, k]
    A = np.stack([A1.ravel(), A2.ravel()], axis=1)
    b = np.linalg.solve(A.T @ A, A.T @ lab.ravel())
    res = (lab.ravel() - A @ b).reshape(T, N)
    S = np.stack([(A1 * res).sum(axis=1), (A2 * res).sum(axis=1)], axis=1)
    Ai = np.linalg.inv(A.T @ A)
    V = Ai @ (S.T @ S) @ Ai
    row.append(f"f{k:02d}:{b[1] / np.sqrt(V[1, 1]):+.2f}")
P(" ".join(row))
P("-- does the daily IC of f02 follow a day-level state? (see the f02 column of the conditioning scan in s07: largest |t| there is 2.16) --")
P("-- persistence of the daily IC of f02: autocorrelation of the IC series --")
d = ic - ic.mean()
P(" ".join(f"lag{l}={(d[l:] * d[:-l]).sum() / (d * d).sum():+.4f}" for l in (1, 2, 5, 10, 21)) + f"   (95% band +/-{1.96 / np.sqrt(T):.4f})")
P("-- the label on f02 and its square, by half (bp per unit, day-clustered t) --")
for a, bq in ((0, 750), (750, 1500)):
    xs = x[a:bq]
    y = lab[a:bq]
    b = (xs * y).sum() / (xs * xs).sum()
    sc = (xs * (y - b * xs)).sum(axis=1)
    P(f"days {a}-{bq - 1}: slope={b:+.3f} (t={b / (np.sqrt((sc ** 2).sum()) / (xs * xs).sum()):+.2f})")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
