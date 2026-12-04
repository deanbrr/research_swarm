"""The continuous outcome (multiple), year shocks, sponsor effects. Public table only."""
import numpy as np
from scipy import stats
import importlib.util, sys

spec = importlib.util.spec_from_file_location("e2", "explore2.py")
# re-declare the helpers instead of importing explore2 (it prints on import)
P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
loss = d["loss"]
known = ~np.isnan(loss)
lm = np.log(d["multiple"][known])
yr = d["year"][known]
print("log multiple: n=%d mean=%.3f sd=%.3f skew=%.3f exkurt=%.3f min=%.3f max=%.3f" % (
    len(lm), lm.mean(), lm.std(ddof=1), stats.skew(lm), stats.kurtosis(lm), lm.min(), lm.max()))
print("quantiles of log multiple", np.round(np.quantile(lm, [.01, .05, .1, .25, .5, .75, .9, .95, .99]), 3))
print("normal quantiles same mean/sd", np.round(lm.mean() + lm.std(ddof=1) * stats.norm.ppf([.01, .05, .1, .25, .5, .75, .9, .95, .99]), 3))
print("share below 0 (loss)", (lm < 0).mean(), " normal implied", stats.norm.cdf(-lm.mean() / lm.std(ddof=1)))
print("shapiro p", stats.shapiro(lm).pvalue)

# year effects in log multiple
print("\n-- year: n, mean log multiple, sd, loss rate")
ym = []
for y in range(15):
    r = yr == y
    ym.append(lm[r].mean())
    print(y, r.sum(), round(lm[r].mean(), 3), round(lm[r].std(ddof=1), 3), round((lm[r] < 0).mean(), 3))
ym = np.array(ym)
# one-way anova: between-year variance component
grand = lm.mean()
ns = np.array([(yr == y).sum() for y in range(15)])
ssb = (ns * (ym - grand) ** 2).sum()
ssw = sum(((lm[yr == y] - ym[y]) ** 2).sum() for y in range(15))
msb = ssb / 14
msw = ssw / (len(lm) - 15)
n0 = (len(lm) - (ns ** 2).sum() / len(lm)) / 14
print("anova: F=%.2f p=%.4g within sd=%.3f between-year sd=%.3f" % (msb / msw, 1 - stats.f.cdf(msb / msw, 14, len(lm) - 15), np.sqrt(msw), np.sqrt(max(0, (msb - msw) / n0))))
print("lag-1 autocorr of year means", np.corrcoef(ym[:-1], ym[1:])[0, 1])
# market level by year
sm = np.array([d["sector_median_multiple"][d["year"] == y].mean() for y in range(20)])
print("corr(year mean log multiple, year mean sector median multiple) =", np.corrcoef(ym, sm[:15])[0, 1])
lr = np.array([loss[known][yr == y].mean() for y in range(15)])
print("corr(year loss rate, year mean sector median multiple) =", np.corrcoef(lr, sm[:15])[0, 1])
print("year mean sector median", np.round(sm, 2))

# sector-year: does sector_median_multiple move by sector-year?
print("\n-- sector median multiple by sector (rows) and year (cols 0..19)")
for s in range(8):
    row = []
    for y in range(20):
        r = (d["sector"] == s) & (d["year"] == y)
        row.append(d["sector_median_multiple"][r].mean() if r.any() else np.nan)
    print(s, " ".join(f"{v:5.1f}" for v in row))

# within-sector: deviation of sector median from the sector's own mean vs outcome
secmean = np.array([d["sector_median_multiple"][d["sector"] == s].mean() for s in range(8)])
dev = d["sector_median_multiple"] - secmean[d["sector"]]
r = known
print("\ncorr(log multiple, sector-median deviation from sector mean) = %.3f" % np.corrcoef(lm, dev[r])[0, 1])
print("corr(log multiple, sector median level) = %.3f" % np.corrcoef(lm, d["sector_median_multiple"][r])[0, 1])
print("corr(log multiple, log premium) = %.3f" % np.corrcoef(lm, np.log(d["entry_multiple"][r] / d["sector_median_multiple"][r]))[0, 1])
print("corr(log multiple, log entry multiple) = %.3f" % np.corrcoef(lm, np.log(d["entry_multiple"][r]))[0, 1])

# sector-year cell means of log multiple vs sector-median deviation
cells = []
for s in range(8):
    for y in range(15):
        rr = known & (d["sector"] == s) & (d["year"] == y)
        if rr.sum() >= 3:
            cells.append((dev[rr].mean(), np.log(d["multiple"][rr]).mean(), rr.sum()))
cells = np.array(cells)
print("sector-year cells (n>=3): %d, corr(dev, mean log multiple) = %.3f" % (len(cells), np.corrcoef(cells[:, 0], cells[:, 1])[0, 1]))
