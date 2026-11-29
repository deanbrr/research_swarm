"""Data-level leakage tests for the f05 burst tilt of e52cd0ec8099 (public dev data only; no scores)."""
import sys
import numpy as np
from scipy import stats

z = np.load(sys.argv[1])
F = z["features"].astype(float); R = z["fwd_returns"].astype(float)
T, N, _ = F.shape
REL, WINDOW, MINHIST = 4.0, 250, 20
sp = F[:, :, 5].std(axis=1)
flag = np.zeros(T, bool)
for s in range(T):
    lo = max(0, s - WINDOW)
    if s - lo >= MINHIST:
        flag[s] = sp[s] > REL * np.median(sp[lo:s])
b = np.where(flag)[0]
nb = np.where(~flag)[0]
print(f"A. burst days (candidate's detector): {len(b)} of {T}; first {b[0]}, last {b[-1]}")
gaps = np.diff(b)
print(f"A. gaps between bursts: min {gaps.min()} median {np.median(gaps):.0f} max {gaps.max()} ; "
      f"lag-1 autocorr of flag {np.corrcoef(flag[:-1], flag[1:])[0,1]:+.3f} ; bursts in thirds "
      f"{flag[:500].sum()}/{flag[500:1000].sum()}/{flag[1000:].sum()}")

def ic(days, h, k=5, kind="s"):
    out = []
    for t in days:
        u = t + h
        if 0 <= u < T:
            x, y = F[t, :, k], R[u]
            out.append(stats.spearmanr(x, y)[0] if kind == "s" else np.corrcoef(x, y)[0, 1])
    out = np.array(out)
    return out.mean(), out.std(ddof=1) / np.sqrt(len(out)), np.abs(out).max(), len(out)

print("B. cross-sectional IC of f05[t] with fwd_returns[t+h]  (h=0 is the label; h=-1 is the return realised on day t, known at the close)")
for h in (-3, -2, -1, 0, 1, 2, 3):
    m, se, mx, n = ic(b, h)
    mp, sep, mxp, _ = ic(b, h, kind="p")
    m2, se2, mx2, n2 = ic(nb, h)
    print(f"B. h={h:+d}: burst days spearman {m:+.4f} (se {se:.4f}, t {m/se:+.2f}, max abs {mx:.3f}, n {n}) pearson {mp:+.4f} (max abs {mxp:.3f}) ; other days spearman {m2:+.4f} (se {se2:.4f}, t {m2/se2:+.2f}, n {n2})")

# C. is the burst-day f05 row a (noisy) copy of the label? R^2 of label on f05, per day
r2 = np.array([np.corrcoef(F[t, :, 5], R[t])[0, 1] ** 2 for t in b])
print(f"C. burst days: R^2 of fwd_returns[t] on f05[t]: mean {r2.mean():.4f} median {np.median(r2):.4f} max {r2.max():.4f} ; "
      f"days with |corr| > 0.5: {(np.sqrt(r2) > 0.5).sum()} ; null expectation of R^2 for 40 independent points 1/39 = {1/39:.4f}")
sgn = np.array([np.corrcoef(F[t, :, 5], R[t])[0, 1] for t in b])
print(f"C. burst days: share with positive pearson corr(f05[t], label[t]) = {(sgn > 0).mean():.3f} ({(sgn>0).sum()} of {len(b)})")

# D. does a burst coincide with unusual label dispersion (a feature built from the label would)?
d = R.std(axis=1)
for h, name in ((-1, "return realised on day t"), (0, "label of day t"), (1, "label of day t+1")):
    bb = np.array([d[t + h] for t in b if 0 <= t + h < T]); oo = np.array([d[t + h] for t in nb if 0 <= t + h < T])
    tt = stats.ttest_ind(bb, oo, equal_var=False)
    print(f"D. cross-sectional std of {name}: burst {bb.mean()*1e4:.2f} bp, other {oo.mean()*1e4:.2f} bp, ratio {bb.mean()/oo.mean():.3f}, welch t {tt.statistic:+.2f}")
am = np.abs(R).mean(axis=1)
print(f"D. mean abs label: burst {am[b].mean()*1e4:.2f} bp, other {am[nb].mean()*1e4:.2f} bp")

# E. gross return of the f05 rank book
def book(v):
    r = np.argsort(np.argsort(v)).astype(float); w = r - r.mean(); return w / np.abs(w).sum()
for h in (-1, 0, 1):
    g = np.array([book(F[t, :, 5]) @ R[t + h] for t in b if 0 <= t + h < T])
    print(f"E. f05 rank book on burst days, held against fwd_returns[t{h:+d}]: mean {g.mean()*1e4:+.2f} bp (se {g.std(ddof=1)/np.sqrt(len(g))*1e4:.2f}), hit {(g>0).mean():.3f}, n {len(g)}")
g = np.array([book(F[t, :, 5]) @ R[t] for t in nb])
print(f"E. f05 rank book on other days, label: mean {g.mean()*1e4:+.3f} bp (se {g.std(ddof=1)/np.sqrt(len(g))*1e4:.3f}), n {len(g)}")
# benchmark: what a rank book of the label itself would earn on burst days (the ceiling a copied label reaches)
c = np.array([book(R[t]) @ R[t] for t in b])
print(f"E. ceiling: rank book of the label itself on burst days: mean {c.mean()*1e4:+.2f} bp ; f05 book captures {np.mean([book(F[t,:,5])@R[t] for t in b])/c.mean()*100:.1f}% of it")

# F. burst-day f05 against the other features of the same day and against the next day's features
print("F. mean spearman of burst-day f05[t] with feature k on day t / day t+1 / day t-1 (features that carry returns would reveal a label-built f05):")
for k in range(12):
    row = []
    for h in (0, 1, -1):
        v = [stats.spearmanr(F[t, :, 5], F[t + h, :, k])[0] for t in b if 0 <= t + h < T]
        row.append(np.mean(v))
    print(f"F. f{k:02d}: same day {row[0]:+.3f}  next day {row[1]:+.3f}  previous day {row[2]:+.3f}")

# G. does any feature at t+1 encode the label of t (i.e. are labels visible in later features), all days
print("G. all days: mean spearman of fwd_returns[t] with feature k at t+1 (a feature that records the last return) and at t:")
for k in range(12):
    a = np.mean([stats.spearmanr(R[t], F[t + 1, :, k])[0] for t in range(0, T - 1, 3)])
    c0 = np.mean([stats.spearmanr(R[t], F[t, :, k])[0] for t in range(0, T - 1, 3)])
    print(f"G. f{k:02d}: with features[t+1] {a:+.4f} ; with features[t] {c0:+.4f}")
