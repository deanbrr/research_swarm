"""Seat B.1 PRIVATE replica, vectorised (thinking aid; NOT evaluator scores; never posted as scores).

Same forecast and the same sizing modes as the candidate template (make_cands.py), computed directly so
that a fine grid of ordinary gross is cheap. Checked against the candidate files' replica at the grid
points that exist as candidates (the 'check' column must be about 1e-16).

usage: uv run --with numpy python scan2.py
"""
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
ANN = np.sqrt(252.0)
d = np.load(DATA)
X = d["features"].astype(np.float64)
R = d["fwd_returns"].astype(np.float64)
T, N, _ = X.shape

x3 = X[:, :, 3] - X[:, :, 3].mean(1, keepdims=True)
al = 1 - 0.5 ** (1 / 2.0)
ema = np.empty_like(x3)
ema[0] = x3[0]
for t in range(1, T):
    ema[t] = al * x3[t] + (1 - al) * ema[t - 1]
carrier = 5.1 * ema
x5 = X[:, :, 5]
s5 = x5.std(1)
burst = np.zeros(T, bool)
thr = np.empty(T)
for t in range(T):
    thr[t] = 3.0 if t == 0 else min(3.0, 3.0 * np.median(s5[:t]))
    burst[t] = s5[t] > thr[t]
assert (burst == (s5 > 3.0)).all()
F = carrier + np.where(burst[:, None], 4.9 * (x5 - x5.mean(1, keepdims=True)), 0.0)
sumF = np.abs(F).sum(1)
csum = np.abs(carrier).sum(1)
# K numerator: mean of sum|carrier| over PAST ordinary days (today's own value on day 0)
kmean = np.empty(T)
acc = 0.0
cnt = 0
for t in range(T):
    kmean[t] = csum[t] if cnt == 0 else acc / cnt
    if not burst[t]:
        acc += csum[t]
        cnt += 1
ordinary = ~burst
after = np.r_[False, burst[:-1]] & ~burst
plain = ordinary & ~after


def score(W):
    W = W - W.mean(1, keepdims=True)
    g = np.abs(W).sum(1)
    W = np.where((g > 1)[:, None], W / np.maximum(g, 1e-300)[:, None], W)
    prev = np.vstack([np.zeros(N), W[:-1]])
    turn = np.abs(W - prev).sum(1)
    net = (W * R).sum(1) - 0.001 * turn
    return net, turn, np.abs(W).sum(1)


def sh(x):
    return x.mean() / x.std(ddof=1) * ANN


def book(mode, g):
    if mode == "norm":
        return F / sumF[:, None]
    if mode == "const":
        return g * F / sumF[:, None]
    if mode == "twostate":
        return np.where(burst, 1.0, g)[:, None] * F / sumF[:, None]
    if mode == "fixed":
        return F * (g / kmean)[:, None]
    raise ValueError(mode)


netA, turnA, gexA = score(book("norm", 1.0))
print("### PRIVATE REPLICA SCAN (vectorised) on the public dev file. NOT evaluator scores. ###")
print("arm A (gross 1 daily): replica_sharpe=%.4f turnover=%.4f" % (sh(netA), turnA.mean()))
for nm, mode, g in (("armA_norm", "norm", 1.0), ("armB_fixed_g070", "fixed", 0.7), ("armB_fixed_g020", "fixed", 0.2), ("ctl_twostate_g070", "twostate", 0.7)):
    p = HERE / ("replica_%s.npz" % nm)
    if p.exists():
        print("check %-20s max_abs_diff_vs_candidate_replica=%.2e" % (nm, np.abs(np.load(p)["net"] - score(book(mode, g))[0]).max()))
grid = (1.0, 0.9, 0.8, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.02, 0.0)
for mode in ("fixed", "twostate"):
    print()
    print("mode=%s  (ordinary gross g; burst days at the cap)" % mode)
    print("g      replica_sharpe  gain_vs_A  turnover  mean_gross  active_fraction  thirds_gain                net_bp(plain/after/burst)")
    for g in grid:
        net, turn, gex = score(book(mode, g))
        print("%.2f   %.4f          %+6.2f%%    %.4f    %.4f      %.4f           %s   %+.2f/%+.2f/%+.2f" % (
            g, sh(net), 100 * (sh(net) / sh(netA) - 1), turn.mean(), gex.mean(), (gex >= 0.5).mean(),
            " ".join("%+6.2f%%" % (100 * (sh(net[i:i + 500]) / sh(netA[i:i + 500]) - 1)) for i in (0, 500, 1000)),
            1e4 * net[plain].mean(), 1e4 * net[after].mean(), 1e4 * net[burst].mean()))
