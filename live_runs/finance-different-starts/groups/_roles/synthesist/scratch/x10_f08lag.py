"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Follow-up on one cell of x09: is there a delayed (lag-1) reversal after f08 shocks? Dose-response,
split halves, and the same statistic for placebo features to gauge how often such a cell appears by chance."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rm = R - R.mean(1, keepdims=True); ivol = Rm.std(0)
Y = Rm / ivol * ivol.mean() * 1e4
def dm(a): return a - a.mean(1, keepdims=True)
base = np.stack([dm(X[:, :, 1]), dm(X[:, :, 3]), dm(X[:, :, 5]), dm(X[:, :, 7] * X[:, :, 10])], 2).reshape(T * N, 4)
beta = np.linalg.lstsq(base, Y.reshape(-1), rcond=None)[0]
E = dm((Y.reshape(-1) - base @ beta).reshape(T, N))
f8 = X[:, :, 8]
sh = np.zeros_like(f8); sh[1:] = f8[1:] - 0.6 * f8[:-1]
print("signed residual label on day k after an f08 shock, by |shock| bin (bp, se):")
for lo, hi in ((1, 1.5), (1.5, 2), (2, 2.5), (2.5, 3), (3, 4), (4, 20)):
    m = (np.abs(sh) >= lo) & (np.abs(sh) < hi); m[0] = False
    row = []
    for k in (0, 1, 2, 3):
        mm = m.copy(); mm[T - k:] = False if k > 0 else mm[T:]
        t_i = np.argwhere(mm)
        v = np.array([np.sign(sh[t, i]) * E[t + k, i] for t, i in t_i if t + k < T])
        row.append("k=%d %+6.1f(%4.1f)" % (k, v.mean(), v.std() / np.sqrt(len(v))))
    print(" |shock| [%.1f,%.1f) n=%5d: " % (lo, hi, m.sum()) + "  ".join(row))
print("\nby half, |shock|>3, k=1:")
for a, b in ((1, 750), (750, 1499)):
    v = np.array([np.sign(sh[t, i]) * E[t + 1, i] for t, i in np.argwhere(np.abs(sh) > 3) if a <= t < b])
    print("  days %d-%d n=%d mean %+.1f se %.1f" % (a, b, len(v), v.mean(), v.std() / np.sqrt(len(v))))
print("\nlinear: slope of E[t+1] on shock[t] and on f08[t] (pooled, day-clustered t)")
def tstat(S, Yv):
    S = dm(S); num = (S * Yv).sum(1); den = (S * S).sum(1); b = num.sum() / den.sum()
    return b, b / (np.sqrt(((num - b * den) ** 2).sum()) / den.sum())
print("  shock[t] -> E[t+1]: %+.2f t=%+.2f" % tstat(sh[1:-1], E[2:]))
print("  shock[t] clipped at 3 -> E[t+1]: %+.2f t=%+.2f" % tstat(np.clip(sh[1:-1], -3, 3), E[2:]))
print("  f08[t]   -> E[t+1]: %+.2f t=%+.2f" % tstat(f8[:-1], E[1:]))
print("  f08[t]   -> E[t]  : %+.2f t=%+.2f" % tstat(f8, E))
# chance gauge: same 'tail event study' cell for each other feature's innovation
print("\nchance gauge: signed E[t+k] after |innovation|> q99.4 of each feature (same share of cells as |f08 shock|>3), k=0..3")
share = (np.abs(sh) > 3).mean()
for kf in range(F):
    x = X[:, :, kf]
    phi = (dm(x)[1:] * dm(x)[:-1]).sum() / (dm(x)[:-1] ** 2).sum()
    inn = np.zeros_like(x); inn[1:] = x[1:] - phi * x[:-1]
    if kf == 5:
        inn = inn / x.std(1, keepdims=True)
    thr = np.quantile(np.abs(inn[1:]), 1 - share)
    idx = np.argwhere(np.abs(inn) > thr)
    row = []
    for k in (0, 1, 2, 3):
        v = np.array([np.sign(inn[t, i]) * E[t + k, i] for t, i in idx if 0 < t and t + k < T])
        row.append("%+5.1f" % (v.mean() / (v.std() / np.sqrt(len(v)))))
    print("  f%02d (phi %.2f, thr %.2f): t at k=0..3: %s" % (kf, phi, thr, " ".join(row)))
