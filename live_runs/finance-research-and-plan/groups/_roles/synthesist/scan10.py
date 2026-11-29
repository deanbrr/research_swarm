"""Day-level state x asset-level feature: does the daily IC of ANY of the 12 features (against the residual label) move with a day-level
state known at the close (daily mean or daily std of any feature)? 288 tests. Public dev file only; descriptive, not a score.
Follows up the scouts' largest cell (IC f11 x mean f07, 0.093)."""
import numpy as np
P = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(P)
X = d["features"].astype(float); R = d["fwd_returns"].astype(float)
T, N, F = X.shape
Rd = R - R.mean(1, keepdims=True); Xd = X - X.mean(1, keepdims=True)
prod = X[:, :, 7] * X[:, :, 10]; prod = prod - prod.mean(1, keepdims=True)
A = np.stack([Xd[:, :, 1], Xd[:, :, 3], Xd[:, :, 5], prod], 2).reshape(-1, 4); y = Rd.reshape(-1)
b = np.linalg.lstsq(A, y, rcond=None)[0]; Res = Rd - (A @ b).reshape(T, N)
def icser(sig, lab):
    s = sig - sig.mean(1, keepdims=True); l = lab - lab.mean(1, keepdims=True)
    return (s * l).sum(1) / np.sqrt((s * s).sum(1) * (l * l).sum(1))
rows = []
for k in range(F):
    c = icser(Xd[:, :, k], Res)
    for j in range(F):
        for nm, D in ((f"mean f{j:02d}", X[:, :, j].mean(1)), (f"std f{j:02d}", X[:, :, j].std(1))):
            r = np.corrcoef(c, D)[0, 1]
            h1 = np.corrcoef(c[:750], D[:750])[0, 1]; h2 = np.corrcoef(c[750:], D[750:])[0, 1]
            rows.append((abs(r), f"IC f{k:02d} x {nm}: corr {r:+.4f} (t about {r*np.sqrt(T):+.2f}) | first half {h1:+.4f} second half {h2:+.4f}"))
rows.sort(reverse=True)
print(f"tests {len(rows)}; 95% band +/-0.0506; outside: {sum(a>0.0506 for a,_ in rows)} (chance {0.05*len(rows):.1f}); beyond 0.085 (|t|>3.3): {sum(a>0.085 for a,_ in rows)} (chance {0.001*len(rows):.2f}); top 6:")
for _, l in rows[:6]: print("  ", l)
