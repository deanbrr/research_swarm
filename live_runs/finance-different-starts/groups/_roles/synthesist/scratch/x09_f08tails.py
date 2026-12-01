"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Tail behaviour of f08 (fat-tailed AR(0.6) feature): label by bins of |f08| and of the f08 shock,
signed and unsigned; same for the other features' extreme cells as a control."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rm = R - R.mean(1, keepdims=True); ivol = Rm.std(0)
Y = Rm / ivol * ivol.mean() * 1e4                 # bp at average vol
def dm(a): return a - a.mean(1, keepdims=True)
base = np.stack([dm(X[:, :, 1]), dm(X[:, :, 3]), dm(X[:, :, 5]), dm(X[:, :, 7] * X[:, :, 10])], 2).reshape(T * N, 4)
beta = np.linalg.lstsq(base, Y.reshape(-1), rcond=None)[0]
E = dm((Y.reshape(-1) - base @ beta).reshape(T, N))  # residual label, bp
f8 = X[:, :, 8]
print("f08 quantiles:", np.round(np.quantile(f8, [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]), 2))
edges = [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 20]
print("\nresidual label (bp) by |f08| bin: n, mean, se, and mean of sign(f08)*label")
a8 = np.abs(f8)
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (a8 >= lo) & (a8 < hi)
    e = E[m]; s = (np.sign(f8) * E)[m]
    print("|f08| in [%.1f,%.1f): n=%6d  mean %+7.1f (se %5.1f)  signed %+7.1f (se %5.1f)  |label| mean %6.1f" % (
        lo, hi, m.sum(), e.mean(), e.std() / np.sqrt(m.sum()), s.mean(), s.std() / np.sqrt(m.sum()), np.abs(e).mean()))
# shock of f08: innovation vs 0.6*lag
sh = np.zeros_like(f8); sh[1:] = f8[1:] - 0.6 * f8[:-1]
print("\nf08 shock quantiles:", np.round(np.quantile(sh[1:], [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]), 2), "kurtosis", ((sh[1:] - sh[1:].mean()) ** 4).mean() / sh[1:].var() ** 2 - 3)
ash = np.abs(sh)
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (ash >= lo) & (ash < hi); m[0] = False
    if m.sum() == 0: continue
    e = E[m]; s = (np.sign(sh) * E)[m]
    print("|shock| in [%.1f,%.1f): n=%6d  mean %+7.1f (se %5.1f)  signed %+7.1f (se %5.1f)" % (
        lo, hi, m.sum(), e.mean(), e.std() / np.sqrt(m.sum()), s.mean(), s.std() / np.sqrt(m.sum())))
# are big f08 shocks clustered by day (like f05 bursts)?
big = ash > 3
print("\ncells with |shock|>3: %d ; days with >=1: %d ; max per day %d ; days with >=3: %d" % (big.sum(), (big.sum(1) > 0).sum(), big.sum(1).max(), (big.sum(1) >= 3).sum()))
print("per-asset count of big shocks: min %d max %d" % (big.sum(0).min(), big.sum(0).max()))
# after a big shock: label over following days, signed by shock sign and unsigned
print("\nevent study after |shock|>3 (residual label, bp): day k after the shock day")
idx = np.argwhere(big)
for k in range(0, 8):
    vals = [E[t + k, i] for t, i in idx if t + k < T]
    sg = [np.sign(sh[t, i]) * E[t + k, i] for t, i in idx if t + k < T]
    vals = np.array(vals); sg = np.array(sg)
    print(" k=%d n=%d unsigned %+6.1f (se %4.1f) signed %+6.1f (se %4.1f)" % (k, len(vals), vals.mean(), vals.std() / np.sqrt(len(vals)), sg.mean(), sg.std() / np.sqrt(len(sg))))
# control: slope of known signals when |f08| large vs small
P = dm(X[:, :, 7] * X[:, :, 10]); z1 = dm(X[:, :, 1])
for nm, s in (("f01", z1), ("f7f10", P), ("f03", dm(X[:, :, 3])), ("f05", dm(X[:, :, 5]))):
    for lo, hi in ((0, 1), (1, 2), (2, 20)):
        m = (a8 >= lo) & (a8 < hi)
        b = (s[m] * Y[m]).sum() / (s[m] ** 2).sum()
        se = Y[m].std() / np.sqrt((s[m] ** 2).sum())
        print("slope of label on %s where |f08| in [%d,%d): %+6.2f (se %.2f) n=%d" % (nm, lo, hi, b, se, m.sum()))
