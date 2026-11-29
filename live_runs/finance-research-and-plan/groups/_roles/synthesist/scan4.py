"""Second-pass descriptive scan of the public dev file, after f07*f10 was found by scan1.py.
Label residualised on f01, f03, raw f05 and the raw f07*f10 product (pooled OLS, day-demeaned). Not a score."""
import numpy as np, itertools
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
b = np.linalg.lstsq(A, y, rcond=None)[0]; Res = (y - A @ b).reshape(T, N)
def icser(sig, lab):
    s = sig - sig.mean(1, keepdims=True); l = lab - lab.mean(1, keepdims=True)
    return (s * l).sum(1) / np.sqrt((s * s).sum(1) * (l * l).sum(1))
tt = lambda c: c.mean() / (c.std(ddof=1) / np.sqrt(len(c)))
print("A. ALL 220 TRIPLE PRODUCTS of within-day z-scores (distinct features) against the residual label")
rows = []
for i, j, k in itertools.combinations(range(F), 3):
    c = icser(Z[:, :, i] * Z[:, :, j] * Z[:, :, k], Res); rows.append((abs(tt(c)), f"f{i:02d}*f{j:02d}*f{k:02d} IC {c.mean():+.4f} t {tt(c):+5.2f}"))
rows.sort(reverse=True)
print(f"  tests {len(rows)}; |t|>2: {sum(a>2 for a,_ in rows)} (chance {0.0455*len(rows):.1f}); |t|>3: {sum(a>3 for a,_ in rows)} (chance {0.0027*len(rows):.2f}); top 4:")
for _, l in rows[:4]: print("   ", l)
print("B. DAY-LEVEL GATING: correlation over days of the daily IC of a signal with a day-level state known at the close")
sigs = {"f01": Xd[:, :, 1], "f03": Xd[:, :, 3], "f05": Xd[:, :, 5], "f07*f10": prod}
states = {}
for k in range(F):
    states[f"mean f{k:02d}"] = X[:, :, k].mean(1); states[f"std f{k:02d}"] = X[:, :, k].std(1)
rows = []
for sn, s in sigs.items():
    c = icser(s, Rd)
    for dn, D in states.items():
        if sn == "f05" and dn == "std f05": continue
        r = np.corrcoef(c, D)[0, 1]; rows.append((abs(r), f"IC {sn} x {dn}: corr {r:+.4f}"))
rows.sort(reverse=True)
print(f"  tests {len(rows)}; 95% band +/-0.0506; outside band: {sum(a>0.0506 for a,_ in rows)} (chance {0.05*len(rows):.1f}); top 4:")
for _, l in rows[:4]: print("   ", l)
print("C. PRODUCT TERM: mean daily IC of the raw f07*f10 product in ten 150-day blocks")
c = icser(prod, Rd); print("  ", " ".join(f"{c[i:i+150].mean():+.4f}" for i in range(0, T, 150)), f"| block se about {c.std(ddof=1)/np.sqrt(150):.4f}")
print("D. SIZE: pooled OLS, day-demeaned, standardised coefficients in bp of next-day return per cross-sectional std (full file)")
sd = A.std(0); print("   f01 %.2f | f03 %.2f | f05 %.2f | f07*f10 %.2f" % tuple(b * sd * 1e4))
