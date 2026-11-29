"""Is there short-horizon continuation in returns beyond what the four known terms explain? Public dev file only; descriptive, not a score.
Residual = day-demeaned label minus pooled-OLS fit on f01, f03, raw f05, raw f07*f10."""
import numpy as np
P = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(P)
X = d["features"].astype(float); R = d["fwd_returns"].astype(float)
T, N, F = X.shape
Rd = R - R.mean(1, keepdims=True); Xd = X - X.mean(1, keepdims=True)
prod = X[:, :, 7] * X[:, :, 10]; prod = prod - prod.mean(1, keepdims=True)
A = np.stack([Xd[:, :, 1], Xd[:, :, 3], Xd[:, :, 5], prod], 2).reshape(-1, 4); y = Rd.reshape(-1)
b = np.linalg.lstsq(A, y, rcond=None)[0]; fit = (A @ b).reshape(T, N); Res = Rd - fit
def icser(sig, lab):
    s = sig - sig.mean(1, keepdims=True); l = lab - lab.mean(1, keepdims=True)
    return (s * l).sum(1) / np.sqrt((s * s).sum(1) * (l * l).sum(1))
tt = lambda c: c.mean() / (c.std(ddof=1) / np.sqrt(len(c)))
print("daily cross-sectional correlation of the RESIDUAL return of day t-k with the residual label of day t (k = lag)")
for k in (1, 2, 3, 4, 5, 7, 10, 15, 20):
    c = icser(Res[:-k], Res[k:]); c2 = icser(Rd[:-k], Rd[k:])
    print(f"  lag {k:2d}: residual {c.mean():+.4f} t {tt(c):+5.2f} | raw day-demeaned return {c2.mean():+.4f} t {tt(c2):+5.2f}")
print("exponentially weighted sum of past residual returns (weights rho^k, known at the close) against the residual label")
for rho in (0.5, 0.7, 0.8, 0.9, 0.95):
    e = np.zeros((T, N))
    for t in range(1, T): e[t] = rho * e[t - 1] + Res[t - 1]
    c = icser(e[20:], Res[20:]); c3 = icser(e[20:], Rd[20:])
    print(f"  rho {rho:.2f}: IC vs residual label {c.mean():+.4f} t {tt(c):+5.2f} | vs label {c3.mean():+.4f} t {tt(c3):+5.2f}")
print("NOTE: the residual uses coefficients fitted on the whole file; with 4 coefficients on 60,000 cells the induced bias is of order 1e-4.")
