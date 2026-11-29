"""Third-pass descriptive scan: AR(1) innovations of each feature, absolute values, and the f08 tail. Public dev file only; not a score.
Label residualised on f01, f03, raw f05 and raw f07*f10 (pooled OLS, day-demeaned)."""
import numpy as np
P = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(P)
X = d["features"].astype(float); R = d["fwd_returns"].astype(float)
T, N, F = X.shape
Rd = R - R.mean(1, keepdims=True); Xd = X - X.mean(1, keepdims=True)
prod = X[:, :, 7] * X[:, :, 10]; prod = prod - prod.mean(1, keepdims=True)
A = np.stack([Xd[:, :, 1], Xd[:, :, 3], Xd[:, :, 5], prod], 2).reshape(-1, 4); y = Rd.reshape(-1)
b = np.linalg.lstsq(A, y, rcond=None)[0]; Res = (y - A @ b).reshape(T, N)
def icser(sig, lab):
    s = sig - sig.mean(1, keepdims=True); l = lab - lab.mean(1, keepdims=True)
    return (s * l).sum(1) / np.sqrt((s * s).sum(1) * (l * l).sum(1))
tt = lambda c: c.mean() / (c.std(ddof=1) / np.sqrt(len(c)))
print("A. per feature, against the residual label: AR(1) innovation x_t - rho*x_{t-1} (day-demeaned), |x|, |innovation|, and innovation of the previous day")
n = 0
for k in range(F):
    x = Xd[:, :, k]; rho = (x[1:] * x[:-1]).sum() / (x[:-1] ** 2).sum()
    inn = np.zeros_like(x); inn[1:] = x[1:] - rho * x[:-1]
    c1 = icser(inn[1:], Res[1:]); c2 = icser(np.abs(x), Res); c3 = icser(np.abs(inn[1:]), Res[1:]); c4 = icser(inn[1:-1], Res[2:])
    n += 4
    print(f"  f{k:02d} rho {rho:+.3f} | innovation IC {c1.mean():+.4f} t {tt(c1):+5.2f} | |x| IC {c2.mean():+.4f} t {tt(c2):+5.2f} | |innovation| IC {c3.mean():+.4f} t {tt(c3):+5.2f} | yesterday's innovation IC {c4.mean():+.4f} t {tt(c4):+5.2f}")
print(f"  tests {n}; by chance about {0.0455*n:.1f} with |t|>2 and {0.0027*n:.2f} with |t|>3")
print("B. f08 tail cells: mean day-demeaned label (bp) and residual label (bp) by signed bucket of raw f08")
x = X[:, :, 8]
for lo, hi in ((-99, -4), (-4, -2.5), (-2.5, -1.5), (-1.5, 1.5), (1.5, 2.5), (2.5, 4), (4, 99)):
    m = (x > lo) & (x <= hi); v = Rd[m] * 1e4; r = Res[m] * 1e4
    print(f"  f08 in ({lo:5.1f},{hi:5.1f}]: cells {m.sum():6d}  label {v.mean():+7.2f} bp (se {v.std()/np.sqrt(m.sum()):.2f})  residual label {r.mean():+7.2f} bp")
print("C. f08 jumps: cells where |f08_t - f08_{t-1}| > 3; label on the jump day and the following days, signed by the jump direction")
dx = np.zeros_like(x); dx[1:] = x[1:] - x[:-1]; jt, ji = np.where(np.abs(dx) > 3)
print(f"  jump cells {len(jt)}")
for s in (0, 1, 2, 3, 5):
    ok = jt + s < T; v = np.sign(dx[jt[ok], ji[ok]]) * Res[jt[ok] + s, ji[ok]] * 1e4
    print(f"  s={s}: signed residual label {v.mean():+7.2f} bp (se {v.std()/np.sqrt(len(v)):.2f}) n {len(v)}")
