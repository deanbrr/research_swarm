# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy"]
# ///
"""Third pass: the f05 burst days and the f08 tail. Usage: recon3.py <train.npz> <outdir>"""
import sys
import numpy as np
from scipy import stats

src, outdir = sys.argv[1], sys.argv[2]
d = np.load(src, allow_pickle=False)
X = d["features"].astype(np.float64)
R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
f = open(f"{outdir}/08_f05_bursts_f08_tail.txt", "w", encoding="utf-8", newline="\n")


def o(s=""):
    f.write(s + "\n")


def xs_corr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def ms(ic):
    return ic.mean(), ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)), len(ic)


rkR = stats.rankdata(R, axis=1)
x5 = X[:, :, 5]
s5 = x5.std(1)
burst = s5 > 3
o("f05 BURST DAYS (daily cross-sectional std of f05 above 3)")
o(f"burst days: {int(burst.sum())} of {T} ({burst.mean():.4f}); std of f05 on burst days: min {s5[burst].min():.2f} median {np.median(s5[burst]):.2f} max {s5[burst].max():.2f}; on other days: min {s5[~burst].min():.2f} median {np.median(s5[~burst]):.2f} max {s5[~burst].max():.2f}")
idx = np.flatnonzero(burst)
gaps = np.diff(idx)
o(f"gaps between consecutive burst days: min {int(gaps.min())} median {np.median(gaps):.0f} max {int(gaps.max())}; consecutive burst days (gap 1): {int((gaps == 1).sum())}; first burst day {int(idx[0])} last {int(idx[-1])}")
o(f"expected adjacent pairs if bursts were independent at this rate: {(T - 1) * burst.mean() ** 2:.1f}; geometric mean gap would be {1 / burst.mean():.1f}")
ic5 = xs_corr(stats.rankdata(x5, axis=1), rkR)
m, t, n = ms(ic5[burst])
o(f"f05 rank IC against the label on burst days: mean {m:.4f} t {t:.2f} days {n}")
m, t, n = ms(ic5[~burst])
o(f"f05 rank IC against the label on the other days: mean {m:.4f} t {t:.2f} days {n}")
for s in (1, 2):
    ics = xs_corr(stats.rankdata(x5[:T - s], axis=1), rkR[s:])
    b = burst[:T - s]
    m, t, n = ms(ics[b])
    o(f"f05[t] on burst days against the return {s} row(s) after the label: mean rank IC {m:.4f} t {t:.2f} days {n}")
ics = xs_corr(stats.rankdata(x5[1:], axis=1), rkR[:-1])
m, t, n = ms(ics[burst[1:]])
o(f"f05[t] on burst days against the return realised on day t (already known): mean rank IC {m:.4f} t {t:.2f} days {n}")
w = x5 - x5.mean(1, keepdims=True)
w = w / np.abs(w).sum(1, keepdims=True)
pnl = (w * R).sum(1)
o(f"same-row return of a gross-1 book proportional to demeaned f05: burst days mean {pnl[burst].mean() * 1e4:.2f} bp (std {pnl[burst].std() * 1e4:.1f} bp); other days mean {pnl[~burst].mean() * 1e4:.2f} bp (std {pnl[~burst].std() * 1e4:.1f} bp)")
o(f"share of the summed same-row return of that book that falls on burst days: {pnl[burst].sum() / pnl.sum():.4f}")
z = (x5 - x5.mean(1, keepdims=True)) / s5[:, None]
o(f"f05 on burst days after dividing by the day's std: excess kurtosis {stats.kurtosis(z[burst].ravel()):.3f}; other days {stats.kurtosis(z[~burst].ravel()):.3f}")
disp = R.std(1)
mkt = R.mean(1)
o(f"return dispersion on burst-day rows: mean {disp[burst].mean() * 1e4:.1f} bp; other rows {disp[~burst].mean() * 1e4:.1f} bp; |market return| burst rows {np.abs(mkt[burst]).mean() * 1e4:.1f} bp other rows {np.abs(mkt[~burst]).mean() * 1e4:.1f} bp")
o("other features on burst days vs other days (pooled std): " + " ".join(f"f{k:02d} {X[burst][:, :, k].std():.3f}/{X[~burst][:, :, k].std():.3f}" for k in range(F) if k != 5))
ic1 = xs_corr(stats.rankdata(X[:, :, 1], axis=1), rkR)
ic3 = xs_corr(stats.rankdata(X[:, :, 3], axis=1), rkR)
o(f"f01 rank IC on burst days {ic1[burst].mean():.4f} other days {ic1[~burst].mean():.4f}; f03 rank IC on burst days {ic3[burst].mean():.4f} other days {ic3[~burst].mean():.4f}")
o(f"does yesterday's information announce a burst? correlation of the burst indicator with: previous day's f05 std {np.corrcoef(burst[1:], s5[:-1])[0, 1]:.4f}; previous row's dispersion {np.corrcoef(burst[1:], disp[:-1])[0, 1]:.4f}; today's daily mean of f09 {np.corrcoef(burst, X[:, :, 9].mean(1))[0, 1]:.4f}; today's f08 std {np.corrcoef(burst, X[:, :, 8].std(1))[0, 1]:.4f}")
o("")
o("EFFECT OF THE BURSTS ON NAIVE PROCESSING")
o(f"pooled std of f05 over the whole file {x5.std():.4f}; over non-burst days only {x5[~burst].std():.4f}; a z-score with the whole-file std shrinks an ordinary day's f05 by a factor {x5[~burst].std() / x5.std():.3f}")
A = (X - X.mean(1, keepdims=True)).reshape(T * N, F)
y = (R - R.mean(1, keepdims=True)).reshape(-1)
c_all, *_ = np.linalg.lstsq(A, y, rcond=None)
nb = np.repeat(~burst, N)
c_nb, *_ = np.linalg.lstsq(A[nb], y[nb], rcond=None)
c_b, *_ = np.linalg.lstsq(A[~nb], y[~nb], rcond=None)
o(f"pooled OLS slope of the day-demeaned label on raw f05 (bp per unit of f05, other 11 features included): all days {c_all[5] * 1e4:.3f}; non-burst days {c_nb[5] * 1e4:.3f}; burst days {c_b[5] * 1e4:.3f}")
o(f"mean |demeaned f05| on burst days {np.abs(x5 - x5.mean(1, keepdims=True))[burst].mean():.3f}; on other days {np.abs(x5 - x5.mean(1, keepdims=True))[~burst].mean():.3f}")
o("")
o("f08 TAIL")
x8 = X[:, :, 8]
s8 = x8.std(1)
q = np.quantile(s8, [0, 0.5, 0.9, 0.99, 1])
o(f"daily cross-sectional std of f08 (min p50 p90 p99 max): " + " ".join(f"{v:.3f}" for v in q))
big = np.abs(x8) > 5
o(f"cells with |f08| > 5: {int(big.sum())}; days containing one: {int(big.any(1).sum())}; assets containing one: {int(big.any(0).sum())}; max per day {int(big.sum(1).max())}")
tt, ii = np.nonzero(big)
after = [abs(x8[t + 1, i]) for t, i in zip(tt, ii) if t + 1 < T]
before = [abs(x8[t - 1, i]) for t, i in zip(tt, ii) if t >= 1]
o(f"|f08| of the same asset one day before such a cell: median {np.median(before):.2f}; one day after: median {np.median(after):.2f} (pooled median |f08| {np.median(np.abs(x8)):.2f})")
yd = R - R.mean(1, keepdims=True)
sg = np.sign(x8[big]) * yd[big]
o(f"sign(f08) x day-demeaned label on those cells: mean {sg.mean() * 1e4:.1f} bp (se {sg.std() / np.sqrt(big.sum()) * 1e4:.1f} bp); mean |demeaned label| there {np.abs(yd[big]).mean() * 1e4:.1f} bp vs {np.abs(yd).mean() * 1e4:.1f} bp overall")
prev = np.array([yd[t - 1, i] for t, i in zip(tt, ii) if t >= 1])
sp = np.array([np.sign(x8[t, i]) for t, i in zip(tt, ii) if t >= 1])
o(f"sign(f08) x the return realised on the day of the cell: mean {(sp * prev).mean() * 1e4:.1f} bp (se {(sp * prev).std() / np.sqrt(len(prev)) * 1e4:.1f} bp); mean |that return| {np.abs(prev).mean() * 1e4:.1f} bp")
o(f"excess kurtosis of f08 pooled {stats.kurtosis(x8.ravel()):.3f}; of its daily change {stats.kurtosis(np.diff(x8, axis=0).ravel()):.3f}")
f.close()
print("done")
