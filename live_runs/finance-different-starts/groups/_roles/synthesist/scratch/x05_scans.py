"""Synthesist private exploration (thinking aid, NOT evidence, NOT evaluator scores).
Scans of kinds the scout share did not list: lagged features (1..10 days), triple products,
time-series z-scores of features, day-level states x features. Target: label in vol units,
after the in-sample linear effect of f01, f03, f05, f07*f10 is removed."""
import numpy as np, itertools
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64); R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rm = R - R.mean(1, keepdims=True)
ivol = Rm.std(0)
Y = Rm / ivol                         # vol units
def dm(a): return a - a.mean(1, keepdims=True)
Z = np.stack([dm(X[:, :, k]) for k in range(F)], axis=2)
P = dm(X[:, :, 7] * X[:, :, 10])
base = np.stack([Z[:, :, 1], Z[:, :, 3], Z[:, :, 5], P], axis=2).reshape(T * N, 4)
y = Y.reshape(T * N)
beta, *_ = np.linalg.lstsq(base, y, rcond=None)
print("in-sample slopes in vol units x1e4:", np.round(beta * 1e4, 1))
E = (y - base @ beta).reshape(T, N)   # residual label, vol units
E = dm(E)

def tstat(S, Y=E, mask=None):
    """day-clustered t of pooled slope of Y on cross-sectionally demeaned S (Fama-MacBeth style sums)."""
    S = dm(S)
    num = (S * Y).sum(1); den = (S * S).sum(1)
    if mask is not None:
        num = num[mask]; den = den[mask]
    b = num.sum() / den.sum()
    se = np.sqrt(((num - b * den) ** 2).sum()) / den.sum()
    return b, b / se

print("\n(1) lagged features: t of slope of residual label on feature observed L days earlier")
print("     " + " ".join("L=%-5d" % L for L in range(0, 11)))
for k in range(F):
    row = []
    for L in range(0, 11):
        S = Z[:T - L, :, k]; Yl = E[L:]
        row.append(tstat(S, Yl)[1])
    print("f%02d  " % k + " ".join("%+6.2f" % v for v in row))
row = []
for L in range(0, 11):
    row.append(tstat(P[:T - L], E[L:])[1])
print("f7f10" + " ".join("%+6.2f" % v for v in row))

print("\n(2) triple products of within-day standardised features: |t|>3 among 220 triples + 12 cubes")
Zs = Z / Z.std(1, keepdims=True)
res = []
for a, b_, c_ in itertools.combinations_with_replacement(range(F), 3):
    if len({a, b_, c_}) == 2: continue
    res.append((tstat(Zs[:, :, a] * Zs[:, :, b_] * Zs[:, :, c_])[1], a, b_, c_))
res.sort(key=lambda r: -abs(r[0]))
print("n tests", len(res), "; top 8:", " ".join("f%02d*f%02d*f%02d:%+.2f" % (a, b_, c_, t) for t, a, b_, c_ in res[:8]))
print("count |t|>2: %d (expected %.1f); |t|>3: %d (expected %.1f)" % (
    sum(abs(r[0]) > 2 for r in res), 0.0455 * len(res), sum(abs(r[0]) > 3 for r in res), 0.0027 * len(res)))

print("\n(3) time-series z-score of each feature vs the asset's own trailing 250-day mean/sd (days>=250)")
for k in range(F):
    x = X[:, :, k]
    cs = np.cumsum(x, 0); cs2 = np.cumsum(x * x, 0)
    W = 250
    m = (cs[W:] - cs[:-W]) / W; v = (cs2[W:] - cs2[:-W]) / W - m * m
    zt = (x[W:] - m) / np.sqrt(v)      # uses rows t-W+1..t for the mean (includes today) -- fine for a scan
    print("f%02d ts-z t=%+.2f ; asset trailing mean (level) t=%+.2f" % (k, tstat(zt, E[W:])[1], tstat(m, E[W:])[1]))

print("\n(4) day-level states x feature slopes: t of interaction (slope of E on z_k * state_t), states standardised")
mkt = R.mean(1)
states = {}
for k in range(F):
    states["mean_f%02d" % k] = X[:, :, k].mean(1)
    states["sd_f%02d" % k] = X[:, :, k].std(1)
states["mkt_today"] = np.r_[0, mkt[:-1]]            # return realised today (known at close t)
states["absmkt_today"] = np.abs(states["mkt_today"])
states["disp_today"] = np.r_[Rm[0].std(), Rm[:-1].std(1)]
states["mkt5"] = np.convolve(np.r_[np.zeros(5), mkt[:-1]], np.ones(5), "valid")[:T]
states["burst_today"] = (X[:, :, 5].std(1) > 3).astype(float)
states["burst_yday"] = np.r_[0, states["burst_today"][:-1]]
sig = {"f%02d" % k: Z[:, :, k] for k in range(F)}; sig["f7f10"] = P
out = []
for sn, sv in states.items():
    s = (sv - sv.mean()) / sv.std()
    for fn, fv in sig.items():
        if sn == "sd_f05" and fn == "f05": continue
        if sn == "burst_today" and fn == "f05": continue
        Yuse = E if fn in ("f01", "f03", "f05", "f7f10") else E
        out.append((tstat(fv * s[:, None], Yuse)[1], sn, fn))
out.sort(key=lambda r: -abs(r[0]))
print("n cells", len(out), "; |t|>2: %d (exp %.1f); |t|>3: %d (exp %.1f)" % (
    sum(abs(r[0]) > 2 for r in out), 0.0455 * len(out), sum(abs(r[0]) > 3 for r in out), 0.0027 * len(out)))
for t, sn, fn in out[:14]:
    print("   %-14s x %-6s t=%+.2f" % (sn, fn, t))
