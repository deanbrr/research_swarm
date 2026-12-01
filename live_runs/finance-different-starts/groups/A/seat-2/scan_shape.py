"""Private scan, experiment E2 (shape of the book on f01, no smoothing in time).

Replica arithmetic: a way to think, NOT evidence.  The grid below was written down before the
first run (see NOTEBOOK.md); it is not extended after looking.
"""

import sys

import numpy as np

sys.path.insert(0, "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
                   "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2")
import replica as rp  # noqa: E402

F, R = rp.load()
T, N, K = F.shape
print("panel", F.shape, R.shape)

f01 = F[:, :, 1]
f03 = F[:, :, 3]


def rank_w(x):
    r = np.argsort(np.argsort(x, axis=1), axis=1).astype(float)
    return r - r.mean(axis=1, keepdims=True)


def zscore(x):
    m = x.mean(axis=1, keepdims=True)
    s = x.std(axis=1, keepdims=True)
    return (x - m) / s


# ---------------------------------------------------------------- the cross-section of f01, f03
for name, x in (("f01", f01), ("f03", f03)):
    z = zscore(x)
    sk = (z ** 3).mean()
    ku = (z ** 4).mean()
    csd = x.std(axis=1)
    rk = rank_w(x)
    rho = np.mean([np.corrcoef(z[t], rk[t])[0, 1] for t in range(T)])
    print("%s: pooled skew of within-day z %+.3f, kurtosis %.3f (normal 3); within-day sd of the raw "
          "feature: mean %.3f, min %.3f, max %.3f; mean corr(z, rank) %.4f; max|z| mean %.2f, p99 %.2f"
          % (name, sk, ku, csd.mean(), csd.min(), csd.max(), rho, np.abs(z).max(axis=1).mean(),
             np.quantile(np.abs(z).max(axis=1), 0.99)))

# ---------------------------------------------------------------- trailing volatility, causal
# vol[t] uses returns rows 0..t-1 only (what returns_hist holds at decision day t).
PRIOR = 20.0


def trailing_var(R, demean, prior=PRIOR, window=None):
    X = R - R.mean(axis=1, keepdims=True) if demean else R
    sq = X ** 2
    cs = np.vstack([np.zeros((1, N)), np.cumsum(sq, axis=0)])  # cs[t] = sum of rows 0..t-1
    out = np.ones((T, N))
    for t in range(T):
        lo = 0 if window is None else max(0, t - window)
        n = t - lo
        if n == 0:
            continue
        ss = cs[t] - cs[lo]
        pooled = ss.sum() / (n * N)
        out[t] = (ss + prior * pooled) / (n + prior)
    return out


var_tot = trailing_var(R, demean=False)
var_dm = trailing_var(R, demean=True)
var_dm250 = trailing_var(R, demean=True, window=250)
vol_tot, vol_dm, vol_dm250 = np.sqrt(var_tot), np.sqrt(var_dm), np.sqrt(var_dm250)
full_sd = R.std(axis=0)
for tt in (20, 60, 250, 750, 1499):
    c = np.corrcoef(vol_tot[tt], full_sd)[0, 1]
    c2 = np.corrcoef(vol_dm[tt], full_sd)[0, 1]
    print("trailing vol at t=%4d: corr with full-sample sd  total %.3f  demeaned %.3f;  max/min ratio "
          "total %.2f demeaned %.2f" % (tt, c, c2, vol_tot[tt].max() / vol_tot[tt].min(),
                                         vol_dm[tt].max() / vol_dm[tt].min()))

# ---------------------------------------------------------------- the grid (fixed in advance)
z1 = zscore(f01)
rk1 = rank_w(f01)
grid = [
    ("incumbent rank(f03)", rank_w(f03)),
    ("S0 control rank(f01)", rk1),
    ("S1 z(f01)", z1),
    ("S2 z(f01)/vol_total", z1 / vol_tot),
    ("S2b z(f01)/vol_demeaned", z1 / vol_dm),
    ("S2c z(f01)/vol_demeaned_250d", z1 / vol_dm250),
    ("S3 z(f01)/var_demeaned", z1 / var_dm),
    ("S4 rank(f01)/vol_demeaned", rk1 / vol_dm),
    ("S5 clip(z(f01),+-2)", np.clip(z1, -2, 2)),
    ("S6 z(f01)*vol_demeaned (anti)", z1 * vol_dm),
]
res = {}
for name, W in grid:
    s, gross, turn, net = rp.summary(W, R)
    res[name] = (s, gross, turn, net)
    print(rp.fmt(name, s))

print()
print("paired, replica, iid delta method (scan only): Sharpe difference, se, z; at 1x and 2x cost")
ctrl = "S0 control rank(f01)"
for name, _ in grid:
    if name == ctrl:
        continue
    s, gross, turn, net = res[name]
    s0, g0, t0, n0 = res[ctrl]
    d1 = rp.sharpe_diff(net, n0)
    d2 = rp.sharpe_diff(gross - 2 * rp.COST * turn, g0 - 2 * rp.COST * t0)
    d0 = rp.sharpe_diff(gross, g0)
    print("%-34s vs control: 0x %+.3f (se %.3f, z %+.2f) | 1x %+.3f (se %.3f, z %+.2f) | 2x %+.3f "
          "(se %.3f, z %+.2f) | turnover %.3f vs %.3f"
          % (name, d0[0], d0[1], d0[2], d1[0], d1[1], d1[2], d2[0], d2[1], d2[2], turn.mean(), t0.mean()))

# equal-turnover reading: what each shape would net if it paid the control's daily cost instead of its own
print()
print("equal-cost reading (replica): each shape's gross return minus the CONTROL's daily cost")
s0, g0, t0, n0 = res[ctrl]
for name, _ in grid:
    s, gross, turn, net = res[name]
    eq = gross - rp.COST * t0.mean()
    print("%-34s sharpe at the control's mean cost %+.3f   (own cost: %+.3f)" % (name, rp.sharpe(eq), s["net"]))

# correlation of daily net returns with the control
print()
for name, _ in grid:
    s, gross, turn, net = res[name]
    print("%-34s corr of daily net with control %.4f" % (name, np.corrcoef(net, n0)[0, 1]))
