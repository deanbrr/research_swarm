"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Is the DIRECTION of f05 on a burst day predictable from anything known the day before
(features at t-1, past returns), and is anything else unusual around burst days?
Also: residual-label variance ratio for f02 / f11 using the residual label."""
import numpy as np
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rm = R - R.mean(1, keepdims=True); ivol = Rm.std(0); Y = Rm / ivol
def dm(a): return a - a.mean(1, keepdims=True)
Z = np.stack([dm(X[:, :, k]) for k in range(F)], 2)
sd5 = X[:, :, 5].std(1); burst = sd5 > 3
bd = np.where(burst)[0]; bd = bd[bd >= 22]
z5 = Z[:, :, 5] / Z[:, :, 5].std(1, keepdims=True)

def xcorr(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    r = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return r.mean(), r.mean() / r.std() * np.sqrt(len(r))

print("burst days used:", len(bd))
print("cross-sectional corr of f05 on burst day t with feature k on day t-1 and day t (mean, t):")
for k in range(F):
    if k == 5:
        m0, t0 = xcorr(z5[bd], z5[bd - 1])
        print("f05(t-1): %+.3f (t=%+.1f)" % (m0, t0)); continue
    m1, t1 = xcorr(z5[bd], Z[bd - 1, :, k]); m0, t0 = xcorr(z5[bd], Z[bd, :, k])
    print("f%02d: t-1 %+.3f (t=%+.1f) | t %+.3f (t=%+.1f)" % (k, m1, t1, m0, t0))
P = dm(X[:, :, 7] * X[:, :, 10])
print("f7f10 t: %+.3f (t=%+.1f)" % xcorr(z5[bd], P[bd]))
print("with past returns (vol units): realised today (R[t-1]), sum of previous 5, 21 days:")
for w in (1, 2, 5, 21):
    past = np.stack([Y[b - w:b].sum(0) for b in bd])
    print("  past %2d-day return: %+.3f (t=%+.1f)" % ((w,) + xcorr(z5[bd], past)))
print("with FUTURE returns after the burst day (vol units): label of day t (should be large), t+1, t+2..t+5:")
ok = bd[bd < T - 6]
print("  label t   : %+.3f (t=%+.1f)" % xcorr(z5[ok], Y[ok]))
print("  label t+1 : %+.3f (t=%+.1f)" % xcorr(z5[ok], Y[ok + 1]))
print("  label t+2..t+5 sum: %+.3f (t=%+.1f)" % xcorr(z5[ok], np.stack([Y[b + 2:b + 6].sum(0) for b in ok])))
# previous burst's f05 vs this burst's f05
prev = bd[:-1]; cur = bd[1:]
print("this burst f05 vs previous burst f05: %+.3f (t=%+.1f)" % xcorr(z5[cur], z5[prev]))

# what do ordinary-day f05 values look like the day before a burst? same assets?
print("f05 (ordinary scale) on day t-1 vs f05 on burst day t: see f05(t-1) above")
# slow-signal performance on burst days vs other days
slow = 10.8 * Z[:, :, 1] + 5.1 * Z[:, :, 3] + 5.8 * P
ws = slow / np.abs(slow).sum(1, keepdims=True)
ps = (ws * R).sum(1) * 1e4
nb = np.roll(burst, 1); nb[0] = False; pb = np.roll(burst, -1); pb[-1] = False
print("\nslow unit-gross book gross pnl (bp): burst days %.1f (se %.1f) | day after %.1f (se %.1f) | day before %.1f (se %.1f) | others %.1f (se %.1f)" % (
    ps[burst].mean(), ps[burst].std() / np.sqrt(burst.sum()), ps[nb].mean(), ps[nb].std() / np.sqrt(nb.sum()),
    ps[pb].mean(), ps[pb].std() / np.sqrt(pb.sum()), ps[~burst & ~nb & ~pb].mean(), ps[~burst & ~nb & ~pb].std() / np.sqrt((~burst & ~nb & ~pb).sum())))
print("cross-sectional sd of the label (vol units): burst %.3f | day after %.3f | others %.3f" % (
    Y[burst].std(1).mean(), Y[nb].std(1).mean(), Y[~burst & ~nb].std(1).mean()))
print("market |return| : burst %.4f | day after %.4f | others %.4f" % (
    np.abs(R[burst].mean(1)).mean(), np.abs(R[nb].mean(1)).mean(), np.abs(R[~burst & ~nb].mean(1)).mean()))
