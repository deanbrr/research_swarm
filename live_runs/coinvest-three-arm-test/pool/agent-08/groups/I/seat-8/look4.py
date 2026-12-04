import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
known = ~np.isnan(D["loss"])
y = D["loss"][known]; yr = D["year"][known]
lm = np.log(np.clip(D["multiple"][known], 0.2, 8.0))
def z(x):  # fill nan with median, standardise
    m = np.nanmedian(x); x2 = np.where(np.isnan(x), m, x); return (x2-x2.mean())/x2.std()
F = {}
r = D["response_days"]; F["resp_log2"] = np.where(np.isnan(r), 0.0, np.log2(np.where(np.isnan(r), 6.0, r)/6.0)); F["no_request"] = np.isnan(r)*1.0
F["synd_log2"] = np.log2(D["syndicate_breadth"]/2.0)
q = D["sponsor_prior_quartile"]; F["quart_steps"] = np.where(np.isnan(q), 0.0, (np.where(np.isnan(q), 2.5, q)-2.5)); F["first_time"] = np.isnan(q)*1.0
g = np.isin(D["sector"], [1,4,6])*1.0
F["lev_in146"] = (D["leverage"]-5.0)*g; F["lev_other"] = (D["leverage"]-5.0)*(1-g)
F["prem25"] = np.log(D["entry_multiple"]/D["sector_median_multiple"])/np.log(1.25)
F["gp_log2"] = np.log2(D["gp_commitment"]/2.0)
F["secmed"] = D["sector_median_multiple"]-11.0
mr = D["management_rollover"]; F["roll10"] = np.where(np.isnan(mr), 0.0, (np.where(np.isnan(mr),35.0,mr)-35.0)/10.0); F["roll_miss"] = np.isnan(mr)*1.0
F["dtd_halvings"] = -np.log2(D["days_to_decide"]/15.0)
F["dtf_hinge"] = (np.clip(D["deal_to_fund_ratio"],0.10,0.20)-0.10)/0.05
F["dtf_log"] = np.log(D["deal_to_fund_ratio"]/0.06)
rg = D["revenue_growth"]; rgf = np.where(np.isnan(rg), 7.5, rg)
F["rg10"] = (rgf-7.5)/10; F["rg10_sq"] = ((rgf-7.5)/10)**2; F["rg_miss"] = np.isnan(rg)*1.0
em = D["ebitda_margin"]; F["margin10"] = (np.where(np.isnan(em),21.75,em)-21.75)/10; F["margin_miss"] = np.isnan(em)*1.0
cc = D["customer_concentration"]; F["cc_log"] = np.where(np.isnan(cc),0.0,np.log(np.where(np.isnan(cc),14.0,cc)/14.0)); F["cc_miss"] = np.isnan(cc)*1.0
ct = D["ceo_tenure"]; F["ceo_new3"] = np.where(np.isnan(ct),0.0,np.clip(3.0-np.where(np.isnan(ct),6.0,ct),0,3)); F["ceo_log"] = np.where(np.isnan(ct),0.0,np.log(np.where(np.isnan(ct),6.1,ct)/6.1)); F["ceo_miss"] = np.isnan(ct)*1.0
F["age_log"] = np.log(D["company_age"]/22.0); F["age_3to9"] = ((D["company_age"]>=3)&(D["company_age"]<=9))*1.0
F["emp_log"] = np.log(D["employees"]/871.0)
F["room_log"] = np.log(D["data_room_size"]/631.0); F["deck10"] = (D["deck_pages"]-63.0)/10
F["site_visits"] = D["site_visits"]-1.0; F["board_seats"] = D["board_seats"]-1.0
F["auction_rounds"] = D["auction_rounds"]-2.0; F["advisor_tier"] = D["advisor_tier"]-2.0
F["fee1"] = (D["fee_terms"]==1)*1.0; F["fee2"] = (D["fee_terms"]==2)*1.0
F["region1"] = (D["region"]==1)*1.0; F["region2"] = (D["region"]==2)*1.0
for s in [0,1,3,4,5,6,7]:
    F["sector%d"%s] = (D["sector"]==s)*1.0   # reference: healthcare (2), the largest
for qq in [2,3,4]:
    F["quarter%d"%qq] = (D["quarter"]==qq)*1.0
names = list(F.keys())
X = np.column_stack([F[k][known] for k in names])
def ols(X, t, fe=None):
    cols = [np.ones(len(t))] if fe is None else [ (fe==v)*1.0 for v in np.unique(fe) ]
    Xb = np.column_stack(cols+[X]); k0 = len(cols)
    beta = np.linalg.lstsq(Xb, t, rcond=None)[0]
    res = t - Xb@beta; s2 = res@res/(len(t)-Xb.shape[1])
    se = np.sqrt(np.diag(s2*np.linalg.pinv(Xb.T@Xb)))
    return beta[k0:], se[k0:], np.sqrt(s2), beta[:k0]
def logit_fit(X, y, l2=1e-6, iters=200):
    Xb = np.column_stack([np.ones(len(y)), X]); b = np.zeros(Xb.shape[1])
    P = np.eye(Xb.shape[1])*l2; P[0,0]=0
    for _ in range(iters):
        p = 1/(1+np.exp(-Xb@b)); W = p*(1-p)
        H = Xb.T@(Xb*W[:,None]) + P; gr = Xb.T@(y-p) - P@b
        step = np.linalg.solve(H, gr); b += step
        if np.abs(step).max()<1e-10: break
    return b[1:], np.sqrt(np.diag(np.linalg.inv(H)))[1:]
b1, se1, s1, _ = ols(X, lm)
b2, se2, s2_, fe = ols(X, lm, fe=yr)
bl, sel = logit_fit(X, y)
A = yr<=7; B = yr>=8
bA, seA, _, _ = ols(X[A], lm[A], fe=yr[A]); bB, seB, _, _ = ols(X[B], lm[B], fe=yr[B])
print("kitchen sink, n=570, %d features. resid sd: no FE %.3f, year FE %.3f" % (len(names), s1, s2_))
print("year effects (log multiple, relative):", np.round(fe-fe.mean(),3), "sd %.3f" % fe.std(ddof=1))
print(f"{'feature':14s} {'OLS t':>7s} {'OLS+yrFE coef':>14s} {'t':>6s} | {'half A t':>8s} {'half B t':>8s} | {'logit coef':>10s} {'z':>6s}")
for i,k in enumerate(names):
    print(f"{k:14s} {b1[i]/se1[i]:7.2f} {b2[i]:14.3f} {b2[i]/se2[i]:6.2f} | {bA[i]/seA[i]:8.2f} {bB[i]/seB[i]:8.2f} | {bl[i]:10.3f} {bl[i]/sel[i]:6.2f}")
