import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
n = len(D["deal_id"])
r = D["response_days"]
F = {}
F["resp_log2"] = np.where(np.isnan(r), np.nan, np.log2(np.where(np.isnan(r), 6.0, r)/6.0)); F["no_request"] = np.isnan(r)*1.0
F["synd_log2"] = np.log2(D["syndicate_breadth"]/2.0)
q = D["sponsor_prior_quartile"]; F["quartile"] = q; F["first_time"] = np.isnan(q)*1.0
F["lev"] = D["leverage"]; F["prem25"] = np.log(D["entry_multiple"]/D["sector_median_multiple"])/np.log(1.25)
F["gp_log2"] = np.log2(D["gp_commitment"]/2.0); F["dtd_halv"] = -np.log2(D["days_to_decide"]/15.0)
F["dtf"] = D["deal_to_fund_ratio"]; F["roll"] = D["management_rollover"]; F["secmed"] = D["sector_median_multiple"]
F["room_log"] = np.log(D["data_room_size"]); F["deck"] = D["deck_pages"]; F["site"] = D["site_visits"]; F["board"] = D["board_seats"]; F["auction"] = D["auction_rounds"]; F["advisor"] = D["advisor_tier"]; F["fee"]=D["fee_terms"]
F["emp_log"] = np.log(D["employees"]); F["age_log"]=np.log(D["company_age"]); F["rg"]=D["revenue_growth"]; F["margin"]=D["ebitda_margin"]; F["cc"]=D["customer_concentration"]; F["ceo"]=D["ceo_tenure"]
names = list(F.keys())
print("pairwise correlations (pairwise complete, all 773 deals), |r|>=0.15 only:")
for i,a in enumerate(names):
    for b in names[i+1:]:
        ok = ~np.isnan(F[a]) & ~np.isnan(F[b])
        if ok.sum()>30 and F[a][ok].std()>0 and F[b][ok].std()>0:
            c = np.corrcoef(F[a][ok], F[b][ok])[0,1]
            if abs(c)>=0.15: print(f"  {a:12s} {b:12s} r={c:6.3f} n={ok.sum()}")
known = ~np.isnan(D["loss"]); y = D["loss"]
print("\nresponse_days: loss rate by bin (matured)")
for lo,hi in [(1,2),(3,4),(5,6),(7,9),(10,14),(15,50)]:
    m = known & (r>=lo) & (r<=hi); print("  %2d-%2d n=%3d loss=%.3f mean log mult=%.3f" % (lo,hi,m.sum(), y[m].mean(), np.log(np.clip(D['multiple'][m],0.2,8)).mean()))
m = known & np.isnan(r); print("  none  n=%3d loss=%.3f mean log mult=%.3f" % (m.sum(), y[m].mean(), np.log(np.clip(D['multiple'][m],0.2,8)).mean()))
print("syndicate_breadth: loss rate by value")
sb = D["syndicate_breadth"]
for lo,hi in [(1,1),(2,2),(3,3),(4,4),(5,6),(7,9),(10,20)]:
    m = known & (sb>=lo) & (sb<=hi); print("  %2d-%2d n=%3d loss=%.3f mean log mult=%.3f" % (lo,hi,m.sum(), y[m].mean(), np.log(np.clip(D['multiple'][m],0.2,8)).mean()))
print("deal_to_fund_ratio: loss rate by bin")
dt = D["deal_to_fund_ratio"]
for lo,hi in [(0,0.04),(0.04,0.07),(0.07,0.10),(0.10,0.15),(0.15,0.20),(0.20,0.41)]:
    m = known & (dt>lo) & (dt<=hi); print("  %.2f-%.2f n=%3d loss=%.3f mean log mult=%.3f" % (lo,hi,m.sum(), y[m].mean(), np.log(np.clip(D['multiple'][m],0.2,8)).mean()))
print("gp_commitment: loss rate by bin")
gp = D["gp_commitment"]
for lo,hi in [(0,1),(1,1.5),(1.5,2),(2,3),(3,4),(4,11)]:
    m = known & (gp>lo) & (gp<=hi); print("  %.1f-%.1f n=%3d loss=%.3f mean log mult=%.3f" % (lo,hi,m.sum(), y[m].mean(), np.log(np.clip(D['multiple'][m],0.2,8)).mean()))
print("entry premium: loss rate by bin")
pr = D["entry_multiple"]/D["sector_median_multiple"]
for lo,hi in [(0,0.8),(0.8,0.9),(0.9,1.0),(1.0,1.1),(1.1,1.25),(1.25,3)]:
    m = known & (pr>lo) & (pr<=hi); print("  %.2f-%.2f n=%3d loss=%.3f mean log mult=%.3f" % (lo,hi,m.sum(), y[m].mean(), np.log(np.clip(D['multiple'][m],0.2,8)).mean()))
print("feature drift: mean by 5-year block (0-4,5-9,10-14,15-19)")
for k in ["synd_log2","gp_log2","prem25","no_request","first_time","lev","dtf","dtd_halv"]:
    print("  %-12s" % k, " ".join("%.3f" % np.nanmean(F[k][(D['year']>=a)&(D['year']<a+5)]) for a in (0,5,10,15)))
