import numpy as np
from scipy import stats
np.set_printoptions(linewidth=200, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
known = ~np.isnan(D["loss"])
y = D["loss"][known]; yr = D["year"][known]; sec = D["sector"][known]
rawlm = np.log(D["multiple"][known])
lm = np.log(np.clip(D["multiple"][known], 0.2, 8.0))
F = {}
r = D["response_days"]; F["resp_log2"] = np.where(np.isnan(r), 0.0, np.log2(np.where(np.isnan(r), 6.0, r)/6.0)); F["no_request"] = np.isnan(r)*1.0
F["synd_log2"] = np.log2(D["syndicate_breadth"]/2.0)
q = D["sponsor_prior_quartile"]; F["quart_steps"] = np.where(np.isnan(q), 0.0, (np.where(np.isnan(q), 2.5, q)-2.5)); F["first_time"] = np.isnan(q)*1.0
g = np.isin(D["sector"], [1,4,6])*1.0
F["lev_in146"] = (D["leverage"]-5.0)*g; F["lev_other"] = (D["leverage"]-5.0)*(1-g)
F["prem25"] = np.log(D["entry_multiple"]/D["sector_median_multiple"])/np.log(1.25)
F["gp_log2"] = np.log2(D["gp_commitment"]/2.0)
cc = D["customer_concentration"]; F["cc_log"] = np.where(np.isnan(cc),0.0,np.log(np.where(np.isnan(cc),14.0,cc)/14.0))
names = list(F.keys())
X = np.column_stack([F[k][known] for k in names])
Xb = np.column_stack([(yr==v)*1.0 for v in np.unique(yr)]+[X])
beta = np.linalg.lstsq(Xb, lm, rcond=None)[0]
res = lm - Xb@beta
print("core model + year FE: resid sd %.3f; skew %.3f; excess kurt %.3f" % (res.std(), stats.skew(res), stats.kurtosis(res)))
print("raw log multiple: sd %.3f skew %.3f kurt %.3f; min %.3f max %.3f" % (rawlm.std(), stats.skew(rawlm), stats.kurtosis(rawlm), rawlm.min(), rawlm.max()))
print("resid quantiles / sd:", np.round(np.percentile(res,[1,5,10,25,50,75,90,95,99])/res.std(),2), " normal:", np.round(stats.norm.ppf([.01,.05,.1,.25,.5,.75,.9,.95,.99]),2))
print("\n== dispersion of residual by sector: sd, mean resid, loss rate, share mult>3")
for s in range(8):
    m = sec==s
    print(s, "n=%3d sd=%.3f mean=%.3f loss=%.3f big=%.3f mean_logm=%.3f" % (m.sum(), res[m].std(), res[m].mean(), y[m].mean(), (D["multiple"][known][m]>3).mean(), lm[m].mean()))
print("Levene across sectors:", stats.levene(*[res[sec==s] for s in range(8)]))
print("\n== dispersion by tercile of other fields: sd of resid (low, mid, high)")
for f in ["leverage","entry_multiple","sector_median_multiple","syndicate_breadth","gp_commitment","deal_to_fund_ratio","employees","company_age","revenue_growth","ebitda_margin","days_to_decide","data_room_size","customer_concentration","management_rollover","ceo_tenure","response_days"]:
    x = D[f][known]; ok = ~np.isnan(x)
    q1,q2 = np.percentile(x[ok],[33.33,66.67])
    t = [ok&(x<=q1), ok&(x>q1)&(x<=q2), ok&(x>q2)]
    print(f"{f:24s}", " ".join("%.3f" % res[m].std() for m in t), " | abs-resid corr %.3f" % np.corrcoef(np.abs(res[ok]), x[ok])[0,1], " miss sd %.3f n=%d" % ((res[~ok].std(), (~ok).sum()) if (~ok).any() else (float('nan'),0)))
for f in ["region","fee_terms","auction_rounds","advisor_tier","board_seats","sponsor_prior_quartile"]:
    x = D[f][known]
    print(f"{f:24s}", " ".join("%s:%.3f(n=%d)" % (v, res[x==v].std(), (x==v).sum()) for v in np.unique(x[~np.isnan(x)])), ("miss:%.3f" % res[np.isnan(x)].std()) if np.isnan(x).any() else "")
print("\n== year effects: FE coefficients", np.round(beta[:15]-beta[:15].mean(),3))
print("corr of year FE with year mean sector_median_multiple:", np.corrcoef(beta[:15], [D["sector_median_multiple"][known][yr==v].mean() for v in range(15)])[0,1])
print("corr of year FE with year mean entry premium:", np.corrcoef(beta[:15], [F["prem25"][known][yr==v].mean() for v in range(15)])[0,1])
print("year FE lag corr:", [round(np.corrcoef(beta[l:15], beta[:15-l])[0,1],3) for l in range(1,8)])
# sponsor effect: leave-one-out mean of residuals of other deals by the same sponsor (all matured)
sp = D["sponsor"][known]
loo = np.full(len(res), np.nan); cnt = np.zeros(len(res))
for s in np.unique(sp):
    m = np.where(sp==s)[0]
    if len(m)>1:
        tot = res[m].sum()
        loo[m] = (tot-res[m])/(len(m)-1); cnt[m] = len(m)-1
ok = ~np.isnan(loo)
print("\n== sponsor effect: corr(resid, leave-one-out sponsor mean resid) all=%.3f (n=%d); with >=5 others=%.3f (n=%d)" % (np.corrcoef(res[ok], loo[ok])[0,1], ok.sum(), np.corrcoef(res[ok&(cnt>=5)], loo[ok&(cnt>=5)])[0,1], (ok&(cnt>=5)).sum()))
# variance components: one-way anova on sponsor
grp = [res[sp==s] for s in np.unique(sp) if (sp==s).sum()>1]
print("anova sponsor F:", stats.f_oneway(*grp))
# strictly past sponsor mean residual (deals matured >= 20 quarters earlier)
per = D["period"][known]
past = np.full(len(res), np.nan); pc = np.zeros(len(res))
for i in range(len(res)):
    m = (sp==sp[i]) & (per <= per[i]-20)
    if m.any(): past[i] = res[m].mean(); pc[i] = m.sum()
ok = ~np.isnan(past)
print("past-only sponsor mean resid: n with past=%d corr=%.3f ; with >=3 past: n=%d corr=%.3f" % (ok.sum(), np.corrcoef(res[ok], past[ok])[0,1], (pc>=3).sum(), np.corrcoef(res[pc>=3], past[pc>=3])[0,1]))
print("biggest sponsors:", sorted([(int((D['sponsor']==s).sum()), int(s)) for s in np.unique(D['sponsor'])], reverse=True)[:8])
