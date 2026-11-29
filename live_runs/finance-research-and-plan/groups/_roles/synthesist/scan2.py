"""Follow-up on the f07*f10 product found by scan1.py. Descriptive statistics of the public dev file only; no score."""
import numpy as np
P = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(P)
X = d["features"].astype(float); R = d["fwd_returns"].astype(float)
T, N, F = X.shape
Rd = R - R.mean(1, keepdims=True)
def zs(a):
    a = a - a.mean(1, keepdims=True); return a / a.std(1, keepdims=True)
def rk(a):
    r = np.argsort(np.argsort(a, 1), 1).astype(float); return r - r.mean(1, keepdims=True)
def icser(sig, lab, rank=False):
    if rank: sig = rk(sig); lab = rk(lab)
    s = sig - sig.mean(1, keepdims=True); l = lab - lab.mean(1, keepdims=True)
    return (s * l).sum(1) / np.sqrt((s * s).sum(1) * (l * l).sum(1))
def ms(c): return f"IC {c.mean():+.4f} t {c.mean()/(c.std(ddof=1)/np.sqrt(len(c))):+6.2f} n {len(c)}"
Z = np.stack([zs(X[:, :, k]) for k in range(F)], 2)
Xd = X - X.mean(1, keepdims=True)
p_z = Z[:, :, 7] * Z[:, :, 10]          # product of within-day z-scores
p_raw = X[:, :, 7] * X[:, :, 10]        # product of raw values
p_dm = Xd[:, :, 7] * Xd[:, :, 10]       # product of day-demeaned values
print("1. FORM OF THE SIGNAL (daily cross-sectional IC against the label)")
print("  product of within-day z-scores  pearson", ms(icser(p_z, Rd)), "| rank", ms(icser(p_z, Rd, True)))
print("  product of raw values           pearson", ms(icser(p_raw, Rd)), "| rank", ms(icser(p_raw, Rd, True)))
print("  product of day-demeaned values  pearson", ms(icser(p_dm, Rd)), "| rank", ms(icser(p_dm, Rd, True)))
print("  sign(f07)*f10 raw               pearson", ms(icser(np.sign(X[:, :, 7]) * X[:, :, 10], Rd)))
print("  f07*sign(f10) raw               pearson", ms(icser(X[:, :, 7] * np.sign(X[:, :, 10]), Rd)))
print("  sign(f07)*sign(f10) raw         pearson", ms(icser(np.sign(X[:, :, 7]) * np.sign(X[:, :, 10]), Rd)))
print("  f07 alone                       pearson", ms(icser(X[:, :, 7], Rd)), "| f10 alone", ms(icser(X[:, :, 10], Rd)))
print("2. STABILITY: mean daily pearson IC of the raw product in five 300-day blocks and two halves")
c = icser(p_raw, Rd)
print("  blocks:", " ".join(f"{c[i:i+300].mean():+.4f}" for i in range(0, T, 300)), "| block se about", f"{c.std(ddof=1)/np.sqrt(300):.4f}")
print("  first half", ms(c[:750]), "| second half", ms(c[750:]))
print("3. DECAY AND TIMING: IC of the raw product at day t against the return s rows after its label (s=0 is the label; negative = already realised)")
for s in (-20, -10, -5, -2, -1, 0, 1, 2, 3, 5, 10, 20, 40):
    if s >= 0: cc = icser(p_raw[:T - s], Rd[s:])
    else: cc = icser(p_raw[-s:], Rd[:T + s])
    print(f"  s={s:+3d}: {ms(cc)}")
print("4. PERSISTENCE AND TURNOVER of the raw product")
r = rk(p_raw)
for L in (1, 5, 20):
    a = (r[L:] * r[:-L]).sum(1) / np.sqrt((r[L:] ** 2).sum(1) * (r[:-L] ** 2).sum(1))
    print(f"  cross-sectional rank autocorrelation lag {L}: {a.mean():.3f}")
w = r / np.abs(r).sum(1, keepdims=True)
print(f"  mean daily sum|w_t - w_t-1| of a gross-1 demeaned-rank book on the product: {np.abs(np.diff(w, axis=0)).sum(1).mean():.3f}")
for k, nm in ((1, 'f01'), (3, 'f03')):
    wk = rk(X[:, :, k]); wk = wk / np.abs(wk).sum(1, keepdims=True)
    print(f"  same for {nm}: {np.abs(np.diff(wk, axis=0)).sum(1).mean():.3f}")
print("5. SHAPE: mean day-demeaned label (bp) by sign quadrant of raw f07 and f10, and by quintile of the raw product")
s7 = X[:, :, 7] > 0; s10 = X[:, :, 10] > 0
for a in (False, True):
    for b in (False, True):
        m = (s7 == a) & (s10 == b); v = Rd[m] * 1e4
        print(f"  f07 {'>0' if a else '<0'} f10 {'>0' if b else '<0'}: mean {v.mean():+6.2f} bp  se {v.std()/np.sqrt(v.size):.2f}  cells {v.size}")
q = np.argsort(np.argsort(p_raw, 1), 1) * 5 // N
print("  product quintiles Q1..Q5 (bp):", " ".join(f"{(Rd[q == i]*1e4).mean():+6.2f}" for i in range(5)), "| se about 1.7")
print("6. OVERLAP WITH KNOWN SIGNALS: mean daily cross-sectional correlation of the raw product with")
for k in range(F):
    cc = icser(p_raw, Xd[:, :, k]); print(f"  f{k:02d}: {cc.mean():+.4f}", end="")
print()
A = np.stack([Xd[:, :, 1], Xd[:, :, 3], Xd[:, :, 5]], 2).reshape(-1, 3); y = Rd.reshape(-1)
b3 = np.linalg.lstsq(A, y, rcond=None)[0]
pp = (p_raw - p_raw.mean(1, keepdims=True)).reshape(-1, 1)
A4 = np.hstack([A, pp]); b4 = np.linalg.lstsq(A4, y, rcond=None)[0]
r2 = lambda A_, b_: 1 - ((y - A_ @ b_) ** 2).sum() / (y ** 2).sum()
print(f"7. POOLED OLS on day-demeaned data: R^2 with f01,f03,f05 = {r2(A, b3):.5f}; adding the raw product = {r2(A4, b4):.5f}; product coefficient {b4[3]*1e4:.3f} bp per unit (sd of demeaned product {pp.std():.3f})")
h = T // 2 * N
bh = np.linalg.lstsq(A4[:h], y[:h], rcond=None)[0]; bh3 = np.linalg.lstsq(A[:h], y[:h], rcond=None)[0]
r2o = lambda A_, b_: 1 - ((y[h:] - A_[h:] @ b_) ** 2).sum() / (y[h:] ** 2).sum()
print(f"   fitted on days 0-749, R^2 on days 750-1499: without product {r2o(A, bh3):.5f}; with product {r2o(A4, bh):.5f}; first-half coefficients bp {np.round(bh*1e4,3)}")
print("8. BURST vs ORDINARY days (f05 daily std > 3): product IC")
burst = X[:, :, 5].std(1) > 3
print("  burst", ms(c[burst]), "| ordinary", ms(c[~burst]))
print("9. PLACEBO: product IC against the label of a randomly permuted day (seed 0), 20 permutations: mean |t| and max |t|")
rng = np.random.default_rng(0); ts = []
for _ in range(20):
    perm = rng.permutation(T); cc = icser(p_raw, Rd[perm]); ts.append(cc.mean() / (cc.std(ddof=1) / np.sqrt(T)))
print(f"  mean |t| {np.mean(np.abs(ts)):.2f} max |t| {np.max(np.abs(ts)):.2f}")
print("10. OTHER PAIRS among the eight features with no marginal relation (f00,f02,f04,f07,f08,f09,f10,f11): raw-product pearson IC, all 28 pairs")
nulls = [0, 2, 4, 7, 8, 9, 10, 11]; rows = []
for i, a in enumerate(nulls):
    for b in nulls[i + 1:]:
        cc = icser(Xd[:, :, a] * Xd[:, :, b], Rd); rows.append((abs(cc.mean() / (cc.std(ddof=1) / np.sqrt(T))), f"f{a:02d}*f{b:02d} {ms(cc)}"))
rows.sort(reverse=True)
for _, l in rows[:5]: print("  ", l)
print("11. THREE-WAY: does a third feature modulate the product? IC of product*z(fk) against label residualised on the product, top 3 by |t|")
res = (y - A4 @ b4).reshape(T, N); rows = []
for k in range(F):
    cc = icser(p_z * Z[:, :, k], res); rows.append((abs(cc.mean() / (cc.std(ddof=1) / np.sqrt(T))), f"f07*f10*f{k:02d} {ms(cc)}"))
rows.sort(reverse=True)
for _, l in rows[:3]: print("  ", l)
