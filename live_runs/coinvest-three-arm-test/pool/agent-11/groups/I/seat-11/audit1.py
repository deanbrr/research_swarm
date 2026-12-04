"""Data audit 1: shape of the public table, missingness, loss rate by year, one-signal logit fits
of each note's signal on the note's own scale (570 known outcomes), halves, and correlations."""
import sys
import numpy as np
from scipy.optimize import minimize

D = np.load(sys.argv[1])
d = {k: D[k] for k in D.files}
n = len(d["deal_id"])
known = ~np.isnan(d["loss"])
y = d["loss"]
print("deals", n, "known", int(known.sum()), "loss rate known %.4f" % y[known].mean())

print("\n== missing share (all 773) and dtype")
for k in D.files:
    a = d[k]
    if a.dtype.kind == "f":
        print("%-24s nan %.3f  min %.3f  med %.3f  max %.3f" % (k, np.isnan(a).mean(), np.nanmin(a), np.nanmedian(a), np.nanmax(a)))
    else:
        u = np.unique(a)
        print("%-24s int  nunique %d  min %d  med %.1f  max %d" % (k, len(u), a.min(), np.median(a), a.max()))

print("\n== loss rate by decision year (known years)")
for yr in range(15):
    m = d["year"] == yr
    print("year %2d  n %3d  loss rate %.3f  mean multiple %.3f" % (yr, m.sum(), y[m].mean(), np.nanmean(d["multiple"][m])))
print("deals per year 15-19:", [int((d["year"] == yr).sum()) for yr in range(15, 20)])


def logit_fit(X, yy, l2=0.0):
    """Plain logistic regression with intercept; returns beta, se."""
    X1 = np.column_stack([np.ones(len(yy)), X])
    p = X1.shape[1]

    def nll(b):
        z = X1 @ b
        return np.sum(np.logaddexp(0, z) - yy * z) + 0.5 * l2 * np.sum(b[1:] ** 2)

    def grad(b):
        z = X1 @ b
        pr = 1 / (1 + np.exp(-z))
        g = X1.T @ (pr - yy)
        g[1:] += l2 * b[1:]
        return g

    r = minimize(nll, np.zeros(p), jac=grad, method="BFGS")
    b = r.x
    pr = 1 / (1 + np.exp(-(X1 @ b)))
    H = (X1 * (pr * (1 - pr))[:, None]).T @ X1 + l2 * np.diag([0] + [1] * (p - 1))
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se


def note_features(d):
    """Each note's signal on the note's own scale, so that the note's log odds ratio is the slope."""
    f = {}
    rd = d["response_days"]
    f["N01 log2(resp/6) [asked]"] = np.log2(rd / 6.0)                      # nan when no request
    f["N02 log2(synd/2)"] = np.log2(d["syndicate_breadth"] / 2.0)
    q = d["sponsor_prior_quartile"]
    f["N03 (quartile-1)/3 [has prior]"] = (q - 1.0) / 3.0
    f["N04 first-time (quartile nan)"] = np.isnan(q).astype(float)
    f["N05 leverage turns"] = d["leverage"].astype(float)
    f["N07 log(prem)/log1.25"] = np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25)
    f["N08 rollover/10"] = d["management_rollover"] / 10.0
    f["N09 no request (resp nan)"] = np.isnan(rd).astype(float)
    f["N10 -log2(days_to_decide)"] = -np.log2(d["days_to_decide"].astype(float))
    r = d["deal_to_fund_ratio"]
    f["N11 clip(ratio,.10,.20)/.05"] = (np.clip(r, 0.10, 0.20) - 0.10) / 0.05
    f["N12 log2(gp_commitment)"] = np.log2(d["gp_commitment"])
    return f


NOTE_LOGOR = {"N01": np.log(1.5), "N02": np.log(2.5), "N03": np.log(2.2), "N04": np.log(0.7), "N05": np.log(1.5),
              "N07": np.log(1.4), "N08": np.log(0.8), "N09": np.log(0.65), "N10": np.log(1.4), "N11": np.log(1.6),
              "N12": np.log(0.45)}

f = note_features(d)
print("\n== one-signal logit fits on known outcomes, note scale: slope (se) z | note log-OR | first half yrs0-7 | second half yrs8-14")
h1 = known & (d["year"] <= 7)
h2 = known & (d["year"] >= 8)
print("half sizes", int(h1.sum()), int(h2.sum()))
for name, x in f.items():
    key = name[:3]
    row = []
    for msk in (known, h1, h2):
        m = msk & ~np.isnan(x)
        b, se = logit_fit(x[m][:, None], y[m])
        row.append((b[1], se[1], int(m.sum())))
    print("%-32s n %3d  b %+.3f (%.3f) z %+.2f | note %+.3f | h1 %+.3f (%.3f) | h2 %+.3f (%.3f) | sd(x) %.3f" % (
        name, row[0][2], row[0][0], row[0][1], row[0][0] / row[0][1], NOTE_LOGOR[key],
        row[1][0], row[1][1], row[2][0], row[2][1], np.nanstd(x[known])))

# N09 measured against a 6-day answer, N01 jointly: loss ~ a + b*log2(rd/6)*asked + c*noask
rd = d["response_days"]
asked = ~np.isnan(rd)
x1 = np.where(asked, np.log2(np.where(asked, rd, 6.0) / 6.0), 0.0)
x2 = (~asked).astype(float)
b, se = logit_fit(np.column_stack([x1, x2])[known], y[known])
print("\nN01+N09 joint: slope per doubling %+.3f (%.3f), no-request vs 6-day %+.3f (%.3f)" % (b[1], se[1], b[2], se[2]))
# N03+N04 joint: quartile step among established, first-time vs top quartile
q = d["sponsor_prior_quartile"]
has = ~np.isnan(q)
x1 = np.where(has, (np.where(has, q, 1.0) - 1.0) / 3.0, 0.0)
x2 = (~has).astype(float)
b, se = logit_fit(np.column_stack([x1, x2])[known], y[known])
print("N03+N04 joint: bottom vs top %+.3f (%.3f), first-time vs top-quartile %+.3f (%.3f)" % (b[1], se[1], b[2], se[2]))
for qq in (1, 2, 3, 4):
    m = known & (q == qq)
    print("  quartile %d n %3d loss %.3f" % (qq, m.sum(), y[m].mean()))
m = known & ~has
print("  first-time n %3d loss %.3f ; established n %3d loss %.3f" % (m.sum(), y[m].mean(), (known & has).sum(), y[known & has].mean()))
m = known & ~asked
print("  no request n %3d loss %.3f ; asked n %3d loss %.3f" % (m.sum(), y[m].mean(), (known & asked).sum(), y[known & asked].mean()))

print("\n== N05 leverage slope by sector group (note sample: sectors 1,4,6)")
lev = d["leverage"]
for nm, grp in (("sectors 1,4,6", [1, 4, 6]), ("other sectors", [0, 2, 3, 5, 7])):
    m = known & np.isin(d["sector"], grp)
    b, se = logit_fit(lev[m][:, None], y[m])
    print("  %-14s n %3d  slope/turn %+.3f (%.3f)  loss rate %.3f" % (nm, m.sum(), b[1], se[1], y[m].mean()))
for s in range(8):
    m = known & (d["sector"] == s)
    b, se = logit_fit(lev[m][:, None], y[m])
    print("  sector %d n %3d loss %.3f lev slope %+.3f (%.3f) mean lev %.2f" % (s, m.sum(), y[m].mean(), b[1], se[1], lev[m].mean()))

print("\n== N11 shape: loss rate by deal_to_fund_ratio bin")
r = d["deal_to_fund_ratio"]
edges = [0, 0.05, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.41]
for lo, hi in zip(edges[:-1], edges[1:]):
    m = known & (r > lo) & (r <= hi)
    print("  (%.3f, %.3f] n %3d loss %.3f" % (lo, hi, m.sum(), y[m].mean() if m.sum() else float("nan")))
