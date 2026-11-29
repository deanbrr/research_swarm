"""Is the fade of f03's relation after day ~1200 visible in anything known at the close? Descriptive, public dev file only."""
import numpy as np
P = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(P)
X = d["features"].astype(float); R = d["fwd_returns"].astype(float)
T, N, F = X.shape
Rd = R - R.mean(1, keepdims=True); Xd = X - X.mean(1, keepdims=True)
def icser(sig, lab):
    s = sig - sig.mean(1, keepdims=True); l = lab - lab.mean(1, keepdims=True)
    return (s * l).sum(1) / np.sqrt((s * s).sum(1) * (l * l).sum(1))
B = 150
blk = lambda v: " ".join(f"{v[i:i+B].mean():+.3f}" for i in range(0, T, B))
c3 = icser(Xd[:, :, 3], Rd)
print("ten 150-day blocks")
print("f03 daily IC            ", blk(c3))
print("f03 x-sectional std     ", blk(X[:, :, 3].std(1)))
print("f03 daily mean          ", blk(X[:, :, 3].mean(1)))
print("corr(f03,f06) same day  ", blk(icser(Xd[:, :, 3], Xd[:, :, 6])))
a = np.r_[np.nan, icser(Xd[1:, :, 3], Xd[:-1, :, 3])]; a[0] = a[1]
print("f03 lag-1 x-sect autocorr", blk(a))
for k in range(F):
    print(f"daily mean f{k:02d}         ", blk(X[:, :, k].mean(1)))
# part of f03 orthogonal to f06 and the part shared with it
print("IC of f03 part explained by f06 (daily regression) and of the residual part, by block")
shared = np.zeros((T, N)); resid = np.zeros((T, N))
for t in range(T):
    x, z = Xd[t, :, 3], Xd[t, :, 6]; be = (x * z).sum() / (z * z).sum(); shared[t] = be * z; resid[t] = x - be * z
print("f06 IC                  ", blk(icser(Xd[:, :, 6], Rd)))
print("f03 residual-on-f06 IC  ", blk(icser(resid, Rd)))
# one-sided CUSUM style: cumulative IC of f03 minus its 0-1199 mean
m = c3[:1200].mean(); cs = np.cumsum(c3 - m)
print(f"f03 mean IC days 0-1199 {m:.4f}; cumulative deviation at days 1200,1300,1400,1499: {cs[1199]:.2f} {cs[1299]:.2f} {cs[1399]:.2f} {cs[1499]:.2f} (daily IC sd {c3.std():.3f}; random-walk sd over 300 days {c3.std()*np.sqrt(300):.2f})")
# how often does a 300-day window of f03 IC as low as 0.005 occur if the true mean is 0.0295? and among 4 signals x 5 blocks
import math
z = (0.0295 - 0.0050) / (c3.std() / math.sqrt(300)); print(f"z of last block vs earlier mean (ignoring selection): {z:.2f}; with 5 blocks x 4 signals = 20 looks, chance of one block this low somewhere: {1-(1-0.5*math.erfc(z/math.sqrt(2)))**20:.2f}")
