"""scout.1 / s11: the f07 x f10 interaction and other non-linear relations to the label in the
public dev file.  Dependence is measured as daily cross-sectional IC or regression slopes in bp;
no trading rule is scored.  Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s11_interaction.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s11_interaction.txt")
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
Z = Xc / X.std(axis=1, keepdims=True)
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
    A = np.stack([c.ravel() for c in Acols], axis=1)
    b = np.linalg.solve(A.T @ A, A.T @ y.ravel())
    res = (y.ravel() - A @ b).reshape(y.shape)
    S = np.stack([(c * res).sum(axis=1) for c in Acols], axis=1)
    Ai = np.linalg.inv(A.T @ A)
    V = Ai @ (S.T @ S) @ Ai
    return b, b / np.sqrt(np.diag(V))


RR = ranks(R)
x7, x10 = X[:, :, 7], X[:, :, 10]
z7, z10 = Z[:, :, 7], Z[:, :, 10]
prod_raw = x7 * x10
prod_z = z7 * z10

P("== s11 the f07 x f10 interaction and other non-linear relations (public dev split) ==")
P()
P("-- each of f07 and f10 alone, and their product: daily Spearman IC with the label --")
for nm, s in (("f07", x7), ("f10", x10), ("f07*f10 (raw values)", prod_raw), ("z07*z10 (within-day z-scores)", prod_z),
              ("sign(z07)*sign(z10)", np.sign(z7) * np.sign(z10)), ("f07+f10", x7 + x10), ("f07-f10", x7 - x10),
              ("min(|z07|,|z10|)*sign(z07*z10)", np.minimum(np.abs(z7), np.abs(z10)) * np.sign(z7 * z10))):
    ic = rowcorr(ranks(s), RR)
    P(f"{nm:32s} mean_IC={ic.mean():+.5f} t={tstat(ic):+6.2f} share_days_IC>0={(ic > 0).mean():.3f}")
icp = rowcorr(ranks(prod_raw), RR)
P("f07*f10 mean IC by third:       " + " ".join(f"days{a}-{b - 1}:{icp[a:b].mean():+.4f}(t={tstat(icp[a:b]):+.1f})" for a, b in ((0, 500), (500, 1000), (1000, 1500))))
P("f07*f10 mean IC by 250-day block: " + " ".join(f"{icp[i * 250:(i + 1) * 250].mean():+.4f}(t={tstat(icp[i * 250:(i + 1) * 250]):+.1f})" for i in range(6)))
P("f07*f10 mean IC, rolling 125 days: " + " ".join(f"{icp[e - 125:e].mean():+.3f}" for e in range(125, T + 1, 125)))
cs = np.cumsum(icp - icp.mean()) / (icp.std(ddof=1) * np.sqrt(T))
P(f"f07*f10 IC: CUSUM statistic={np.abs(cs).max():.3f} (5% critical value 1.36); lag-1 autocorrelation of the daily IC={np.corrcoef(icp[1:], icp[:-1])[0, 1]:+.4f}")
P(f"f07*f10 IC on f05 burst days: {icp[burst].mean():+.4f} (n={int(burst.sum())}); other days: {icp[~burst].mean():+.4f}")

P()
P("-- mean market-demeaned label (bp per day) by within-day tercile of f07 (rows) and of f10 (columns); se about "
  f"{(Rx * 1e4).std() / np.sqrt(T * N / 9):.1f} per cell --")
t7 = np.minimum((ranks(x7) - 1) // (N / 3), 2).astype(int)
t10 = np.minimum((ranks(x10) - 1) // (N / 3), 2).astype(int)
lab = Rx * 1e4
P("               f10 low    f10 mid    f10 high")
for a, nm in enumerate(("f07 low ", "f07 mid ", "f07 high")):
    P(f"{nm}      " + " ".join(f"{lab[(t7 == a) & (t10 == b)].mean():+9.2f}" for b in range(3)))
P("-- the same by within-day quintile (rows f07 q1..q5, columns f10 q1..q5) --")
q7 = np.minimum((ranks(x7) - 1) // (N / 5), 4).astype(int)
q10 = np.minimum((ranks(x10) - 1) // (N / 5), 4).astype(int)
for a in range(5):
    P(f"f07 q{a + 1}: " + " ".join(f"{lab[(q7 == a) & (q10 == b)].mean():+8.2f}" for b in range(5)))
P(f"se per quintile cell about {(Rx * 1e4).std() / np.sqrt(T * N / 25):.1f} bp")

P()
P("-- slope of the label on f07 (bp per unit, pooled, day-clustered t) within each within-day quintile of f10, and the reverse --")
for nm, xa, qb in (("slope on f07 by quintile of f10", Xc[:, :, 7], q10), ("slope on f10 by quintile of f07", Xc[:, :, 10], q7)):
    row = []
    for g in range(5):
        m = (qb == g)
        xs = np.where(m, xa, 0.0)
        b, t = clustered([xs], lab)
        row.append(f"q{g + 1}:{b[0]:+.2f}(t={t[0]:+.1f})")
    P(f"{nm}: " + " ".join(row))

P()
P("-- pooled regression of the market-demeaned label (bp) with the product next to the linear terms (day-clustered t) --")
names = ["f01", "f03", "f05", "f07", "f10", "f07*f10"]
pc = prod_raw - prod_raw.mean(axis=1, keepdims=True)
cols = [Xc[:, :, 1], Xc[:, :, 3], Xc[:, :, 5], Xc[:, :, 7], Xc[:, :, 10], pc]
b, t = clustered(cols, lab)
for nm, bb, tt_, c in zip(names, b, t, cols):
    P(f"{nm:8s} slope={bb:+8.3f} bp per unit (t={tt_:+6.2f}); cross-sectional sd of the regressor={c.std():.3f}; bp per one sd={bb * c.std():+.2f}")
P("the product's slope by third of the period: " + " ".join(
    f"days{a}-{bq - 1}:{clustered([c[a:bq] for c in cols], lab[a:bq])[0][5]:+.3f}(t={clustered([c[a:bq] for c in cols], lab[a:bq])[1][5]:+.2f})"
    for a, bq in ((0, 500), (500, 1000), (1000, 1500))))
P(f"cross-sectional correlation of the product with the other informative features (mean over days): "
  + " ".join(f"f{k:02d}:{rowcorr(prod_raw, X[:, :, k]).mean():+.4f}" for k in (1, 3, 5, 6, 7, 10)))

P()
P("-- persistence of the product --")
rp = ranks(prod_raw)
LG = (0, 1, 2, 3, 5, 10, 21, 42)
P("rank autocorrelation of f07*f10 at lag L:      " + " ".join(f"L={l}:{(rowcorr(rp[:T - l], rp[l:]).mean() if l else 1.0):+.3f}" for l in LG))
P("IC of f07[t-L]*f10[t-L] with fwd_returns[t]:   " + " ".join(f"L={l}:{rowcorr(rp[:T - l], RR[l:]).mean():+.4f}" for l in LG))
v = rp - rp.mean(axis=1, keepdims=True)
v = v / np.abs(v).sum(axis=1, keepdims=True)
ch = np.abs(v[1:] - v[:-1]).sum(axis=1)
P(f"day-to-day L1 change of the demeaned unit-gross rank vector of f07*f10: mean={ch.mean():.4f} median={np.median(ch):.4f}")


def ema(x, h):
    a = 1 - 0.5 ** (1.0 / h)
    e = np.empty_like(x)
    e[0] = x[0]
    for t0 in range(1, T):
        e[t0] = a * x[t0] + (1 - a) * e[t0 - 1]
    return e


row = []
for h in (1, 2, 3, 5, 10, 21):
    e = ema(prod_raw, h)
    r = ranks(e)
    vv = r - r.mean(axis=1, keepdims=True)
    vv = vv / np.abs(vv).sum(axis=1, keepdims=True)
    row.append(f"h={h}:IC={rowcorr(r, RR).mean():+.4f},L1={np.abs(vv[1:] - vv[:-1]).sum(axis=1).mean():.3f}")
P("EMA of the product, IC with the label and L1 change of its rank vector: " + " ".join(row))

P()
P("-- wider scans for other non-linear relations (daily Spearman IC with the label, f05 clipped at 3 within-day sd) --")
Zc = np.clip(Z, -3, 3)
res = {}
for a in range(F):
    for b in range(F):
        if a != b:
            ic = rowcorr(ranks(Zc[:, :, a] * np.abs(Zc[:, :, b])), RR)
            res[(a, b)] = (ic.mean(), tstat(ic))
ts = np.array([v_[1] for v_ in res.values()])
base = {}
for a in range(F):
    ic = rowcorr(ranks(Zc[:, :, a]), RR)
    base[a] = tstat(ic)
P(f"z_a * |z_b|, 132 ordered pairs: |t|>3: {int((np.abs(ts) > 3).sum())}; of these with a in (f01, f03, f05, f06), whose own IC is already significant: "
  f"{int(sum(1 for (a, b), v_ in res.items() if abs(v_[1]) > 3 and a in (1, 3, 5, 6)))}")
other = {k: v_ for k, v_ in res.items() if k[0] not in (1, 3, 5, 6)}
top = sorted(other.items(), key=lambda kv: -abs(kv[1][1]))[:5]
P("largest |t| with a not in (f01, f03, f05, f06): " + " ".join(f"z{a:02d}*|z{b:02d}|:t={v_[1]:+.2f}" for (a, b), v_ in top))
res2 = {}
for a in range(F):
    for b in range(a + 1, F):
        ic = rowcorr(ranks(np.abs(Zc[:, :, a]) * np.abs(Zc[:, :, b])), RR)
        res2[(a, b)] = (ic.mean(), tstat(ic))
ts2 = np.array([v_[1] for v_ in res2.values()])
top = sorted(res2.items(), key=lambda kv: -abs(kv[1][1]))[:4]
P(f"|z_a| * |z_b|, 66 pairs: |t|>2: {int((np.abs(ts2) > 2).sum())} (chance {0.0455 * 66:.1f}); |t|>3: {int((np.abs(ts2) > 3).sum())}; largest: " +
  " ".join(f"|z{a:02d}|*|z{b:02d}|:t={v_[1]:+.2f}" for (a, b), v_ in top))
P("three-way products with f07*f10 (does a third feature switch the interaction?): " + " ".join(
    f"*z{k:02d}:t={tstat(rowcorr(ranks(Zc[:, :, 7] * Zc[:, :, 10] * Zc[:, :, k]), RR)):+.2f}" for k in range(F) if k not in (7, 10)))
c9 = X[:, :, 9].mean(axis=1)
r_ = np.corrcoef(icp, c9)[0, 1]
P(f"correlation of the daily IC of f07*f10 with f09's common component c[t]: {r_:+.4f} (t={r_ * np.sqrt(T - 2) / np.sqrt(1 - r_ * r_):+.2f})")

P()
P("-- U-shape candidates from the scan in s10: f08 and f04 --")
for k in (8, 4):
    a = np.abs(X[:, :, k] - np.median(X[:, :, k], axis=1, keepdims=True))
    ic = rowcorr(ranks(a), RR)
    P(f"IC of |f{k:02d} - median| with the label: mean={ic.mean():+.5f} t={tstat(ic):+.2f}; by third: " +
      " ".join(f"{ic[i * 500:(i + 1) * 500].mean():+.4f}(t={tstat(ic[i * 500:(i + 1) * 500]):+.1f})" for i in range(3)) +
      "; by 250-day block: " + " ".join(f"{ic[i * 250:(i + 1) * 250].mean():+.3f}" for i in range(6)))
    sq = Xc[:, :, k] ** 2
    sq = sq - sq.mean(axis=1, keepdims=True)
    b, t = clustered([Xc[:, :, k], sq], lab)
    P(f"   pooled regression on f{k:02d} and f{k:02d}^2: linear {b[0]:+.3f} (t={t[0]:+.2f}); square {b[1]:+.3f} bp per unit^2 (t={t[1]:+.2f})")
    sqc = np.clip(Xc[:, :, k], -3, 3) ** 2
    sqc = sqc - sqc.mean(axis=1, keepdims=True)
    b, t = clustered([Xc[:, :, k], sqc], lab)
    P(f"   the same with the feature clipped at +/-3 before squaring: square {b[1]:+.3f} (t={t[1]:+.2f})")
P("with 12 features scanned for a U-shape, the largest |t| expected by chance is about 2.0-2.4; Bonferroni 5% threshold = "
  f"{stats.norm.isf(0.025 / 12):.2f}")

P()
P("-- all effects together: pooled regression of the market-demeaned label (bp), day-clustered t --")
cz = (c9 - c9.mean()) / c9.std()
sq8 = np.clip(Xc[:, :, 8], -3, 3) ** 2
sq8 = sq8 - sq8.mean(axis=1, keepdims=True)
names = ["f01", "f03", "f05", "f07*f10", "f01*c", "f03*c", "f08^2(clip3)", "f06"]
cols = [Xc[:, :, 1], Xc[:, :, 3], Xc[:, :, 5], pc, Xc[:, :, 1] * cz[:, None], Xc[:, :, 3] * cz[:, None], sq8, Xc[:, :, 6]]
b, t = clustered(cols, lab)
for nm, bb, tt_, c in zip(names, b, t, cols):
    P(f"{nm:14s} slope={bb:+8.3f} (t={tt_:+6.2f}); bp per one pooled sd of the regressor={bb * c.std():+.2f}")
A = np.stack([c.ravel() for c in cols], axis=1)
fit = (A @ b).reshape(T, N)
P(f"sd of the fitted part={fit.std():.2f} bp; R2={1 - ((lab - fit) ** 2).sum() / (lab ** 2).sum():.5f}")
P("mean daily Spearman IC of fitted combinations, fitted on one half and judged on the other (mean of both directions):")
sets = {
    "f01,f03,f05": [0, 1, 2],
    "f01,f03,f05,f07*f10": [0, 1, 2, 3],
    "f01,f03,f05,f07*f10,f01*c,f03*c": [0, 1, 2, 3, 4, 5],
    "all eight terms": list(range(8)),
}
for nm, idx in sets.items():
    oos, ins = [], []
    for tr, te in ((slice(0, 750), slice(750, 1500)), (slice(750, 1500), slice(0, 750))):
        Atr = np.stack([cols[j][tr].ravel() for j in idx], axis=1)
        Ate = np.stack([cols[j][te].ravel() for j in idx], axis=1)
        bb = np.linalg.solve(Atr.T @ Atr, Atr.T @ lab[tr].ravel())
        ins.append(rowcorr(ranks((Atr @ bb).reshape(-1, N)), RR[tr]).mean())
        oos.append(rowcorr(ranks((Ate @ bb).reshape(-1, N)), RR[te]).mean())
    P(f"{nm:34s} in-sample IC={np.mean(ins):+.4f}  out-of-sample IC={np.mean(oos):+.4f}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
