"""Overview of the public table: sizes, missingness, loss by year, field distributions."""
import sys
import numpy as np

PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
n = len(d["deal_id"])
loss = d["loss"]
known = ~np.isnan(loss)
print("deals", n, "known", int(known.sum()), "loss rate known %.4f" % loss[known].mean())
print()
print("field               dtype    nan%   min      p25      med      p75      max     nuniq")
for k in d:
    v = d[k].astype(float)
    ok = ~np.isnan(v)
    q = np.percentile(v[ok], [0, 25, 50, 75, 100])
    print("%-22s %-8s %5.1f %8.3f %8.3f %8.3f %8.3f %8.3f %6d" % (
        k, d[k].dtype, 100 * (1 - ok.mean()), q[0], q[1], q[2], q[3], q[4], len(np.unique(v[ok]))))
print()
print("year  n   known  loss_rate  mean_multiple  no_request_share  mean_sector_median_multiple")
for y in range(20):
    m = d["year"] == y
    k = m & known
    lr = loss[k].mean() if k.any() else float("nan")
    mm = d["multiple"][k].mean() if k.any() else float("nan")
    print("%3d %4d %5d   %7.3f   %8.3f   %8.3f   %8.3f" % (
        y, m.sum(), k.sum(), lr, mm, np.isnan(d["response_days"][m]).mean(), d["sector_median_multiple"][m].mean()))
print()
print("sponsors:", len(np.unique(d["sponsor"])))
sp, cnt = np.unique(d["sponsor"], return_counts=True)
print("deals per sponsor: min %d med %d max %d" % (cnt.min(), np.median(cnt), cnt.max()))
print("categoricals (labelled rows): value n loss_rate")
for k in ["sector", "region", "sponsor_prior_quartile", "fee_terms", "auction_rounds", "advisor_tier",
          "site_visits", "board_seats", "syndicate_breadth", "quarter"]:
    v = d[k].astype(float)
    print(k)
    vals = np.unique(v[~np.isnan(v)])
    for x in vals:
        m = known & (v == x)
        if m.sum() > 0:
            print("   %6.1f  n=%4d  loss=%.3f" % (x, m.sum(), loss[m].mean()))
    m = known & np.isnan(v)
    if m.sum() > 0:
        print("      NaN  n=%4d  loss=%.3f" % (m.sum(), loss[m].mean()))
