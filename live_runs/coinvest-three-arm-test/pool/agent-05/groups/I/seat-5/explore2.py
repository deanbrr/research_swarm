"""Field-note checks on the labelled rows of the public table (facts about the data, no scores).

1. breadth within bands of deal_to_fund_ratio; window within auction_rounds
2. gp_commitment: variation within sponsor; loss below / at / above the modal band
3. response_days: absolute, and relative to the sponsor's own earlier median; no-request by year
4. missing flags
"""
import numpy as np

PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
loss = d["loss"]
K = ~np.isnan(loss)


def cell(mask):
    m = mask & K
    n = int(m.sum())
    if n == 0:
        return "n=   0"
    p = loss[m].mean()
    se = np.sqrt(max(p * (1 - p), 1e-9) / n)
    return "n=%4d loss=%.3f (se %.3f)" % (n, p, se)


print("== 1a. syndicate_breadth x deal_to_fund_ratio band ==")
dfr = d["deal_to_fund_ratio"]
br = d["syndicate_breadth"]
print("corr(log2 breadth, dfr) all rows: %.3f" % np.corrcoef(np.log2(br), dfr)[0, 1])
print("corr(log2 breadth, log dfr) all rows: %.3f" % np.corrcoef(np.log2(br), np.log(dfr))[0, 1])
bands = [(0, 0.045), (0.045, 0.075), (0.075, 0.10), (0.10, 0.41)]
bb = [(1, 2), (3, 4), (5, 7), (8, 99)]
for lo, hi in bands:
    row = "dfr [%.3f,%.3f): " % (lo, hi)
    for a, b in bb:
        row += " | br %d-%d %s" % (a, b, cell((dfr >= lo) & (dfr < hi) & (br >= a) & (br <= b)))
    print(row)
print("dfr bands alone:")
for lo, hi in [(0, 0.03), (0.03, 0.05), (0.05, 0.075), (0.075, 0.10), (0.10, 0.125), (0.125, 0.15), (0.15, 0.20), (0.20, 0.41)]:
    print("  dfr [%.3f,%.3f): %s" % (lo, hi, cell((dfr >= lo) & (dfr < hi))))

print()
print("== 1b. days_to_decide x auction_rounds ==")
dd = d["days_to_decide"]
ar = d["auction_rounds"]
for r in (1, 2, 3):
    m = ar == r
    print("rounds %d: median window %.0f, mean log2 window %.3f" % (r, np.median(dd[m]), np.log2(dd[m]).mean()))
wb = [(0, 9), (10, 14), (15, 20), (21, 999)]
for r in (1, 2, 3):
    row = "rounds %d: " % r
    for a, b in wb:
        row += " | win %d-%d %s" % (a, b, cell((ar == r) & (dd >= a) & (dd <= b)))
    print(row)
print("window alone:")
for a, b in [(0, 7), (8, 10), (11, 14), (15, 20), (21, 29), (30, 999)]:
    print("  win %d-%d: %s" % (a, b, cell((dd >= a) & (dd <= b))))

print()
print("== 2. gp_commitment within sponsor ==")
gp = d["gp_commitment"]
sp = d["sponsor"]
nvals = []
within_sd = []
for s in np.unique(sp):
    m = sp == s
    if m.sum() >= 2:
        nvals.append(len(np.unique(gp[m])))
        within_sd.append(np.std(np.log2(gp[m])))
print("sponsors with >=2 deals: %d; median distinct gp values per sponsor: %.1f; share with 1 value: %.3f" % (
    len(nvals), np.median(nvals), np.mean(np.array(nvals) == 1)))
print("sd of log2 gp: overall %.3f; mean within-sponsor sd %.3f" % (np.std(np.log2(gp)), np.mean(within_sd)))
# does gp change over time within sponsor (per fund)?
ex = [s for s in np.unique(sp) if (sp == s).sum() >= 15][:4]
for s in ex:
    m = sp == s
    print("  sponsor %d: n=%d gp by year:" % (s, m.sum()), " ".join("%d:%.2f" % (y, g) for y, g in zip(d["year"][m], gp[m])))
for lo, hi in [(0, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 4.0), (4.0, 99)]:
    print("  gp [%.1f,%.1f): %s" % (lo, hi, cell((gp >= lo) & (gp < hi))))

print()
print("== 3. response_days ==")
rd = d["response_days"]
for a, b in [(1, 2), (3, 4), (5, 6), (7, 9), (10, 14), (15, 99)]:
    print("  days %d-%d: %s" % (a, b, cell((rd >= a) & (rd <= b))))
print("  no request: %s" % cell(np.isnan(rd)))
print("  request   : %s" % cell(~np.isnan(rd)))
# relative to sponsor's own earlier median
rel = np.full(len(rd), np.nan)
spmed = np.full(len(rd), np.nan)
for i in range(len(rd)):
    m = (sp == sp[i]) & (d["period"] < d["period"][i]) & ~np.isnan(rd)
    if m.sum() >= 2 and not np.isnan(rd[i]):
        spmed[i] = np.median(rd[m])
        rel[i] = np.log2(rd[i] / spmed[i])
ok = K & ~np.isnan(rel)
print("  rows with sponsor's earlier median (>=2 earlier answers), labelled: %d" % ok.sum())
la = np.log2(rd / 6.0)
for name, x in [("log2(days/6)", la), ("log2(days/own earlier median)", rel), ("log2(own earlier median/6)", np.log2(spmed / 6.0))]:
    xx = x[ok]
    yy = loss[ok]
    print("  corr(loss, %s) on those rows: %.3f" % (name, np.corrcoef(xx, yy)[0, 1]))
for a, b in [(-9, -0.75), (-0.75, -0.25), (-0.25, 0.25), (0.25, 0.75), (0.75, 9)]:
    print("  rel [%.2f,%.2f): %s" % (a, b, cell(~np.isnan(rel) & (rel >= a) & (rel < b))))
print("  sd of log2 days: overall %.3f" % np.nanstd(la))
ws = [np.nanstd(la[sp == s]) for s in np.unique(sp) if (~np.isnan(rd[sp == s])).sum() >= 4]
print("  mean within-sponsor sd of log2 days (sponsors with >=4 answers, n=%d): %.3f" % (len(ws), np.mean(ws)))

print()
print("== 4. missing flags ==")
for k in ["management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure", "sponsor_prior_quartile", "response_days"]:
    v = d[k]
    print("  %-24s missing: %s | reported: %s" % (k, cell(np.isnan(v)), cell(~np.isnan(v))))
nm = sum(np.isnan(d[k]).astype(int) for k in ["management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure"])
for c in range(0, 5):
    print("  count of not-reported company fields = %d: %s" % (c, cell(nm == c)))

print()
print("== 5. others (terciles) ==")
for k in ["data_room_size", "deck_pages", "leverage", "management_rollover", "revenue_growth", "ebitda_margin",
          "customer_concentration", "ceo_tenure", "company_age", "employees", "entry_multiple", "sector_median_multiple"]:
    v = d[k].astype(float)
    q = np.nanpercentile(v[K], [0, 20, 40, 60, 80, 100])
    row = "  %-24s" % k
    for i in range(5):
        hi = q[i + 1] + (1e-9 if i == 4 else 0)
        m = (v >= q[i]) & (v < hi)
        mm = m & K
        row += " [%.1f..] %.3f(n%d)" % (q[i], loss[mm].mean() if mm.any() else float("nan"), mm.sum())
    print(row)
prem = np.log(d["entry_multiple"] / d["sector_median_multiple"])
q = np.percentile(prem[K], [0, 20, 40, 60, 80, 100])
row = "  %-24s" % "log(entry/sector med)"
for i in range(5):
    hi = q[i + 1] + (1e-9 if i == 4 else 0)
    mm = (prem >= q[i]) & (prem < hi) & K
    row += " [%.2f..] %.3f(n%d)" % (q[i], loss[mm].mean(), mm.sum())
print(row)
