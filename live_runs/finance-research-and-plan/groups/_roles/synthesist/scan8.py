"""Risk side: (A) does any square or pairwise product of features predict the SIZE of the next residual move? (B) does the size of the
four-term effect scale with an asset's volatility? Public dev file only; descriptive, not a score."""
import numpy as np
P = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(P)
X = d["features"].astype(float); R = d["fwd_returns"].astype(float)
T, N, F = X.shape
Rd = R - R.mean(1, keepdims=True); Xd = X - X.mean(1, keepdims=True)
def zs(a):
    a = a - a.mean(1, keepdims=True); return a / a.std(1, keepdims=True)
Z = np.stack([zs(X[:, :, k]) for k in range(F)], 2)
prod = X[:, :, 7] * X[:, :, 10]; prod = prod - prod.mean(1, keepdims=True)
A = np.stack([Xd[:, :, 1], Xd[:, :, 3], Xd[:, :, 5], prod], 2).reshape(-1, 4); y = Rd.reshape(-1)
b = np.linalg.lstsq(A, y, rcond=None)[0]; fit = (A @ b).reshape(T, N); Res = Rd - fit
vol = Res.std(0); absr = np.abs(Res) / vol   # size of the move in units of the asset's own volatility
def icser(sig, lab):
    s = sig - sig.mean(1, keepdims=True); l = lab - lab.mean(1, keepdims=True)
    return (s * l).sum(1) / np.sqrt((s * s).sum(1) * (l * l).sum(1))
tt = lambda c: c.mean() / (c.std(ddof=1) / np.sqrt(len(c)))
rows = []
for j in range(F):
    c = icser(Z[:, :, j], absr); rows.append((abs(tt(c)), f"f{j:02d} IC {c.mean():+.4f} t {tt(c):+5.2f}"))
    for k in range(j, F):
        c = icser(Z[:, :, j] * Z[:, :, k], absr); rows.append((abs(tt(c)), f"f{j:02d}*f{k:02d} IC {c.mean():+.4f} t {tt(c):+5.2f}"))
rows.sort(reverse=True)
print(f"A. size of the next residual move (|residual| / asset vol) against features, squares and pairwise products: tests {len(rows)}; |t|>2: {sum(a>2 for a,_ in rows)} (chance {0.0455*len(rows):.1f}); |t|>3: {sum(a>3 for a,_ in rows)} (chance {0.0027*len(rows):.2f}); top 4:")
for _, l in rows[:4]: print("   ", l)
print("B. per-asset slope of the day-demeaned label on the four-term fitted value (1.0 = the pooled effect), against the asset's residual volatility")
sl = np.array([(fit[:, i] * Rd[:, i]).sum() / (fit[:, i] ** 2).sum() for i in range(N)])
se = np.array([Res[:, i].std() / np.sqrt((fit[:, i] ** 2).sum()) for i in range(N)])
print(f"   asset residual vol: min {vol.min()*1e4:.0f} bp max {vol.max()*1e4:.0f} bp; slopes: mean {sl.mean():.3f} sd across assets {sl.std(ddof=1):.3f}; mean standard error of one slope {se.mean():.3f}")
r = np.corrcoef(sl, vol)[0, 1]; lr = np.polyfit(np.log(vol), np.log(np.clip(sl, 0.05, None)), 1)[0]
print(f"   correlation of slope with vol across the 40 assets: {r:+.3f} (95% band about +/-0.31); log-log slope {lr:+.2f} (0 = effect in return units is the same for all assets; 1 = effect proportional to the asset's vol)")
o = np.argsort(vol); lo, hi = o[:20], o[20:]
print(f"   20 lowest-vol assets: mean slope {sl[lo].mean():.3f} (mean vol {vol[lo].mean()*1e4:.0f} bp); 20 highest-vol: mean slope {sl[hi].mean():.3f} (mean vol {vol[hi].mean()*1e4:.0f} bp); se of each group mean about {se.mean()/np.sqrt(20):.3f}")
