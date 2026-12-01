"""scout.1 / s15: is the slow level of f09's common component c[t] (the cross-sectional mean of
f09) a state that changes how the other features relate to the label?  Exploratory: several
smoothings and sub-periods are tried and ALL of them are printed.  Dependence is measured as
regression slopes in bp or as daily cross-sectional IC; no trading rule is scored.
Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s15_regime_c.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s15_regime_c.txt")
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
c = X[:, :, 9].mean(axis=1)
prod = X[:, :, 7] * X[:, :, 10]
pc = prod - prod.mean(axis=1, keepdims=True)


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def ranks(a):
    return stats.rankdata(a, axis=1)


def tstat(v):
    v = np.asarray(v, dtype=float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(v.size))


def ema(x, h):
    if h == 0:
        return x.copy()
    a = 1 - 0.5 ** (1.0 / h)
    e = np.empty_like(x)
    e[0] = x[0]
    for t in range(1, len(x)):
        e[t] = a * x[t] + (1 - a) * e[t - 1]
    return e


def inter_t(x, s, sl):
    """t (day-clustered) of the x*s term in label ~ x + x*s over the day slice sl; s standardised on the slice."""
    xs = x[sl]
    ss = s[sl]
    ss = (ss - ss.mean()) / ss.std()
    A1, A2 = xs, xs * ss[:, None]
    y = lab[sl]
    A = np.stack([A1.ravel(), A2.ravel()], axis=1)
    b = np.linalg.solve(A.T @ A, A.T @ y.ravel())
    res = (y.ravel() - A @ b).reshape(y.shape)
    S = np.stack([(A1 * res).sum(axis=1), (A2 * res).sum(axis=1)], axis=1)
    Ai = np.linalg.inv(A.T @ A)
    V = Ai @ (S.T @ S) @ Ai
    return b[1], b[1] / np.sqrt(V[1, 1])


RR = ranks(R)
sigx = {"f01": Xc[:, :, 1], "f03": Xc[:, :, 3], "f05": Xc[:, :, 5], "f07*f10": pc}
sigic = {"f01": rowcorr(ranks(X[:, :, 1]), RR), "f03": rowcorr(ranks(X[:, :, 3]), RR),
         "f05": rowcorr(ranks(X[:, :, 5]), RR), "f07*f10": rowcorr(ranks(prod), RR)}
HS = (0, 2, 5, 10, 21, 42, 63, 126)
P("== s15 the level of f09's common component as a state (public dev split) ==")
P("c[t] = cross-sectional mean of f09 on day t (known at the close of day t). s_h[t] = causal EMA of c with half-life h days (h=0: c itself).")
P()
P("-- (1) t of the interaction x * s_h in the pooled regression label ~ x + x*s_h (day-clustered), by smoothing h and by period --")
for per, sl in (("all days 0-1499", slice(0, T)), ("days 0-999 only", slice(0, 1000)), ("days 1000-1499 only", slice(1000, T)),
                ("days 0-749 only", slice(0, 750)), ("days 750-1499 only", slice(750, T))):
    P(f"[{per}]   " + " ".join(f"h={h:<4d}" for h in HS))
    for nm, x in sigx.items():
        P(f"  {nm:8s} " + " ".join(f"{inter_t(x, ema(c, h), sl)[1]:+6.2f}" for h in HS))
P("number of t-values printed above: 160; they are strongly dependent across h and across overlapping periods")

P()
P("-- (2) the same interaction in bp: slope of each signal when s_21 (EMA of c, half-life 21) is in its lowest / middle / highest third --")
s21 = ema(c, 21)
q1, q2 = np.percentile(s21, [100 / 3, 200 / 3])
grp = np.digitize(s21, [q1, q2])
P(f"terciles of s_21: low <= {q1:+.3f} < mid <= {q2:+.3f} < high")
for nm, x in sigx.items():
    row = []
    for g in range(3):
        m = grp == g
        xs, y = x[m], lab[m]
        b = (xs * y).sum() / (xs * xs).sum()
        sc = (xs * (y - b * xs)).sum(axis=1)
        se = np.sqrt((sc ** 2).sum()) / (xs * xs).sum()
        row.append(f"{b:+.2f}(t={b / se:+.1f})")
    P(f"  {nm:8s} slope bp per unit: low={row[0]} mid={row[1]} high={row[2]}")
P("mean daily IC by tercile of s_21:")
for nm, ic in sigic.items():
    P(f"  {nm:8s} low={ic[grp == 0].mean():+.4f}(t={tstat(ic[grp == 0]):+.1f}) mid={ic[grp == 1].mean():+.4f}(t={tstat(ic[grp == 1]):+.1f}) high={ic[grp == 2].mean():+.4f}(t={tstat(ic[grp == 2]):+.1f})")
P("days in the highest third of s_21 by 250-day block: " + " ".join(str(int((grp[i * 250:(i + 1) * 250] == 2).sum())) for i in range(6)))

P()
P("-- (3) block level: correlation between the block mean of c and the block mean IC of each signal --")
for L in (25, 50, 125, 250):
    nb = T // L
    bc = np.array([c[i * L:(i + 1) * L].mean() for i in range(nb)])
    row = []
    for nm, ic in sigic.items():
        bi = np.array([ic[i * L:(i + 1) * L].mean() for i in range(nb)])
        r, p = stats.spearmanr(bc, bi)
        row.append(f"{nm}:{r:+.3f}(p={p:.3f})")
    P(f"blocks of {L:3d} days (n={nb:2d}), Spearman: " + " ".join(row))
P("the same using only days 0-999:")
for L in (25, 50, 125):
    nb = 1000 // L
    bc = np.array([c[i * L:(i + 1) * L].mean() for i in range(nb)])
    row = []
    for nm, ic in sigic.items():
        bi = np.array([ic[i * L:(i + 1) * L].mean() for i in range(nb)])
        r, p = stats.spearmanr(bc, bi)
        row.append(f"{nm}:{r:+.3f}(p={p:.3f})")
    P(f"blocks of {L:3d} days (n={nb:2d}), Spearman: " + " ".join(row))

P()
P("-- (4) placebo: the same block-level correlation with the block mean of the cross-sectional mean of every OTHER feature (125-day blocks, n=12) --")
L = 125
nb = T // L
for nm, ic in sigic.items():
    bi = np.array([ic[i * L:(i + 1) * L].mean() for i in range(nb)])
    row = []
    for j in range(F):
        m = X[:, :, j].mean(axis=1)
        bm = np.array([m[i * L:(i + 1) * L].mean() for i in range(nb)])
        row.append(f"f{j:02d}:{stats.spearmanr(bm, bi)[0]:+.2f}")
    P(f"  {nm:8s} " + " ".join(row))
P("   (with n=12 a Spearman correlation has sd 0.30 under independence; |r| > 0.59 is p < 0.05)")

P()
P("-- (5) 125-day windows side by side --")
P("window_end   mean_c   IC_f01   IC_f03   IC_f05   IC_f07*f10")
for e in range(125, T + 1, 125):
    P(f"{e:9d} {c[e - 125:e].mean():+8.2f} " + " ".join(f"{sigic[nm][e - 125:e].mean():+8.4f}" for nm in ("f01", "f03", "f05", "f07*f10")))

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
