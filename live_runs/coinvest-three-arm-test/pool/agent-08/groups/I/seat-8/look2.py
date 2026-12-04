import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
known = ~np.isnan(D["loss"])
y = D["loss"]; yr = D["year"]
A = known & (yr <= 7); B = known & (yr >= 8)
print("halves: A years0-7 n=%d rate=%.3f ; B years8-14 n=%d rate=%.3f" % (A.sum(), y[A].mean(), B.sum(), y[B].mean()))
cont = ["gp_commitment","response_days","days_to_decide","syndicate_breadth","data_room_size","deck_pages","deal_to_fund_ratio","leverage","entry_multiple","sector_median_multiple","management_rollover","revenue_growth","ebitda_margin","customer_concentration","ceo_tenure","company_age","employees"]
D["entry_premium"] = D["entry_multiple"]/D["sector_median_multiple"]
D["lev_over_entry"] = D["leverage"]/D["entry_multiple"]
cont += ["entry_premium","lev_over_entry"]
cat = ["sector","region","sponsor_prior_quartile","fee_terms","auction_rounds","advisor_tier","site_visits","board_seats","quarter"]
def row(mask):
    return "%5.3f(n=%3d)" % (y[mask].mean() if mask.any() else float('nan'), mask.sum())
print("\n== continuous fields: loss rate by tercile (cuts from all 570 matured), halves A | B | all; then missing class")
for f in cont:
    x = D[f]; ok = known & ~np.isnan(x)
    q1, q2 = np.percentile(x[ok], [33.33, 66.67])
    t = [ok & (x <= q1), ok & (x > q1) & (x <= q2), ok & (x > q2)]
    s = f"{f:24s} cuts=({q1:8.3f},{q2:8.3f}) "
    for name, H in (("A",A),("B",B),("all",known)):
        s += name + ": " + " ".join(row(m & H) for m in t) + " | "
    miss = known & np.isnan(x)
    if miss.any():
        s += "MISSING A:%s B:%s" % (row(miss & A), row(miss & B))
    print(s)
print("\n== categorical fields: loss rate by class, halves A | B | all")
for f in cat:
    x = D[f]
    vals = np.unique(x[~np.isnan(x)])
    print(f)
    for v in vals:
        m = known & (x == v)
        print("   %4.0f  A:%s  B:%s  all:%s" % (v, row(m & A), row(m & B), row(m)))
    miss = known & np.isnan(x)
    if miss.any():
        print("   miss  A:%s  B:%s  all:%s" % (row(miss & A), row(miss & B), row(miss)))
