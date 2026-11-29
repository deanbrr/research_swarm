"""Descriptive scan of the public dev file for structure the scouts did not test.
Not a score: rank/Pearson ICs of transformed features against the label. All tests are listed, with the count."""
import numpy as np, sys
P = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(P)
X = d["features"].astype(float); R = d["fwd_returns"].astype(float)
T, N, F = X.shape
Rd = R - R.mean(1, keepdims=True)
def zs(a):
    a = a - a.mean(1, keepdims=True)
    return a / a.std(1, keepdims=True)
Z = np.stack([zs(X[:, :, k]) for k in range(F)], 2)
def ic(sig, lab=Rd, mask=None):
    """mean daily Pearson IC and t-stat; sig [T,N]"""
    s = sig - sig.mean(1, keepdims=True); l = lab - lab.mean(1, keepdims=True)
    num = (s * l).sum(1); den = np.sqrt((s * s).sum(1) * (l * l).sum(1))
    ok = den > 0
    if mask is not None: ok &= mask
    c = num[ok] / den[ok]
    return c.mean(), c.mean() / (c.std(ddof=1) / np.sqrt(len(c))), len(c)
out = []
def rep(name, sig, lab=Rd, mask=None, store=True):
    m, t, n = ic(sig, lab, mask)
    line = f"{name:<46s} IC {m:+.4f}  t {t:+6.2f}  days {n}"
    if store: out.append((abs(t), line))
    return line
bstd = X[:, :, 5].std(1); burst = bstd > 3
print("burst days", burst.sum())
# residual label after removing linear part of f01,f03,f05(raw) per pooled OLS on day-demeaned
Xd = X - X.mean(1, keepdims=True)
A = Xd[:, :, [1, 3, 5]].reshape(-1, 3); y = Rd.reshape(-1)
b = np.linalg.lstsq(A, y, rcond=None)[0]
print("pooled OLS bp per raw unit f01,f03,f05:", np.round(b * 1e4, 3))
Res = (y - A @ b).reshape(T, N)
print("\n== A. products and squares of within-day z-scores vs label (78 tests) and vs residual label")
for j in range(F):
    for k in range(j, F):
        s = Z[:, :, j] * Z[:, :, k]
        m1, t1, _ = ic(s); m2, t2, _ = ic(s, Res)
        out.append((abs(t2), f"prod f{j:02d}*f{k:02d}  label IC {m1:+.4f} t {t1:+5.2f} | residual-label IC {m2:+.4f} t {t2:+5.2f}"))
print("\n== B. time changes and time-series deviations (per feature: 1d change, 5d change, minus trailing 60d mean)")
for k in range(F):
    x = X[:, :, k]
    for L in (1, 5):
        dx = np.zeros_like(x); dx[L:] = x[L:] - x[:-L]
        m = np.ones(T, bool); m[:L] = False
        m2, t2, n = ic(dx, Res, m)
        out.append((abs(t2), f"change{L}d f{k:02d}  residual-label IC {m2:+.4f} t {t2:+5.2f}"))
    cs = np.cumsum(x, 0); tr = np.zeros_like(x); tr[60:] = (cs[60:] - cs[:-60]) / 60
    m = np.ones(T, bool); m[:60] = False
    m2, t2, n = ic(x - tr, Res, m); out.append((abs(t2), f"minus60dmean f{k:02d}  residual-label IC {m2:+.4f} t {t2:+5.2f}"))
    m2, t2, n = ic(tr, Res, m); out.append((abs(t2), f"trail60dmean f{k:02d}  residual-label IC {m2:+.4f} t {t2:+5.2f}"))
print("\n== C. past return x feature interactions (past 1d and 5d day-demeaned return times z-feature) vs residual label")
for L in (1, 5):
    pr = np.zeros((T, N))
    cs = np.cumsum(Rd, 0)
    pr[L:] = cs[L - 1:-1] - (cs[:-L] - Rd[:-L]) if False else 0
    for t in range(L, T): pr[t] = Rd[t - L:t].sum(0)
    m = np.ones(T, bool); m[:L] = False
    prz = np.zeros_like(pr); prz[L:] = zs(pr[L:])
    m2, t2, n = ic(prz, Res, m); out.append((abs(t2), f"past{L}d return alone  residual-label IC {m2:+.4f} t {t2:+5.2f}"))
    for k in range(F):
        m2, t2, n = ic(prz * Z[:, :, k], Res, m); out.append((abs(t2), f"past{L}d ret * f{k:02d}  residual-label IC {m2:+.4f} t {t2:+5.2f}"))
print("\n== D. |feature| and sign asymmetry vs |residual| (does a feature predict the size of the move) : skipped, scouts did 24 tests")
out.sort(reverse=True)
print(f"\nTOTAL TESTS {len(out)}; expected count with |t|>2 by chance {0.0455*len(out):.1f}, |t|>3 {0.0027*len(out):.2f}")
print("observed |t|>2:", sum(1 for a, _ in out if a > 2), " |t|>3:", sum(1 for a, _ in out if a > 3), " |t|>4:", sum(1 for a, _ in out if a > 4))
print("TOP 25 by |t|:")
for a, l in out[:25]: print("  ", l)
