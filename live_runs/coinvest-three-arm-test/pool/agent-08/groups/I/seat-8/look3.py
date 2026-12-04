import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
known = ~np.isnan(D["loss"])
y = D["loss"][known]
def feats(D):
    F = {}
    r = D["response_days"]; F["resp_log2"] = np.where(np.isnan(r), 0.0, np.log2(np.where(np.isnan(r), 6.0, r)/6.0)); F["no_request"] = np.isnan(r)*1.0
    F["synd_log2"] = np.log2(D["syndicate_breadth"]/2.0)
    q = D["sponsor_prior_quartile"]; F["quart_steps"] = np.where(np.isnan(q), 0.0, (np.where(np.isnan(q), 2.5, q)-2.5)); F["first_time"] = np.isnan(q)*1.0
    F["lev"] = D["leverage"]-5.0
    F["prem25"] = np.log(D["entry_multiple"]/D["sector_median_multiple"])/np.log(1.25)
    F["secmed"] = (D["sector_median_multiple"]-11.0)
    mr = D["management_rollover"]; F["roll10"] = np.where(np.isnan(mr), 0.0, (np.where(np.isnan(mr),35.0,mr)-35.0)/10.0); F["roll_miss"] = np.isnan(mr)*1.0
    F["dtd_halvings"] = -np.log2(D["days_to_decide"]/15.0)
    F["dtf_hinge"] = (np.clip(D["deal_to_fund_ratio"],0.10,0.20)-0.10)/0.05
    F["gp_log2"] = np.log2(D["gp_commitment"]/2.0)
    return F
F = feats(D)
claims = {"resp_log2": np.log(1.5), "no_request": np.log(0.65), "synd_log2": np.log(2.5), "quart_steps": np.log(2.2)/3, "first_time": np.log(0.7),
          "lev": np.log(1.5), "prem25": np.log(1.4), "roll10": np.log(0.8), "dtd_halvings": np.log(1.4), "dtf_hinge": np.log(1.6), "gp_log2": np.log(0.45)}
def logit_fit(X, y, l2=0.0, iters=100):
    Xb = np.column_stack([np.ones(len(y)), X]); b = np.zeros(Xb.shape[1])
    P = np.eye(Xb.shape[1])*l2; P[0,0]=0
    for _ in range(iters):
        p = 1/(1+np.exp(-Xb@b)); W = p*(1-p)
        H = Xb.T@(Xb*W[:,None]) + P; g = Xb.T@(y-p) - P@b
        step = np.linalg.solve(H, g); b += step
        if np.abs(step).max()<1e-10: break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    ll = np.sum(y*np.log(p)+(1-y)*np.log(1-p))
    return b, se, ll
names = list(F.keys())
X = np.column_stack([F[k][known] for k in names])
print("== univariate logit (each feature alone; missing indicator jointly where relevant)")
for k in names:
    b, se, ll = logit_fit(F[k][known][:,None], y)
    print(f"{k:14s} coef={b[1]:7.3f} se={se[1]:6.3f} z={b[1]/se[1]:6.2f}  claim={claims.get(k, float('nan')):7.3f}")
print("\n== multivariate logit, the note features together (n=570)")
b, se, ll = logit_fit(X, y)
b0, se0, ll0 = logit_fit(np.zeros((len(y),0)), y)
print("loglik null %.2f full %.2f" % (ll0, ll))
for i,k in enumerate(names):
    print(f"{k:14s} coef={b[i+1]:7.3f} se={se[i+1]:6.3f} z={b[i+1]/se[i+1]:6.2f}  claim={claims.get(k, float('nan')):7.3f}")
print("\n== halves stability, multivariate: years 0-7 then 8-14")
yr = D["year"][known]
for nm, m in (("A", yr<=7), ("B", yr>=8)):
    bh, seh, _ = logit_fit(X[m], y[m])
    print(nm, " ".join(f"{k}={bh[i+1]:.2f}({seh[i+1]:.2f})" for i,k in enumerate(names)))
print("\n== leverage by sector group (N05: sectors 1,4,6)")
sec = D["sector"][known]
g = np.isin(sec, [1,4,6])
for nm, m in (("sectors 1,4,6", g), ("other sectors", ~g)):
    bh, seh, _ = logit_fit(X[m], y[m])
    i = names.index("lev")
    print(nm, "n=%d" % m.sum(), "lev coef=%.3f se=%.3f" % (bh[i+1], seh[i+1]))
for s in range(8):
    m = sec==s
    bh, seh, _ = logit_fit(F["lev"][known][m][:,None], y[m])
    print("  sector", s, "n=%d" % m.sum(), "univariate lev coef=%.3f se=%.3f" % (bh[1], seh[1]))
print("\n== OLS of log(multiple) clipped to [0.2, 8] on the same features")
lm = np.log(np.clip(D["multiple"][known], 0.2, 8.0))
Xb = np.column_stack([np.ones(len(y)), X])
beta, res, rk, sv = np.linalg.lstsq(Xb, lm, rcond=None)
resid = lm - Xb@beta; s2 = resid@resid/(len(y)-Xb.shape[1])
seb = np.sqrt(np.diag(s2*np.linalg.inv(Xb.T@Xb)))
print("resid sd %.3f  sd of log mult %.3f  R2 %.3f" % (np.sqrt(s2), lm.std(), 1-resid.var()/lm.var()))
for i,k in enumerate(names):
    print(f"{k:14s} coef={beta[i+1]:7.3f} se={seb[i+1]:6.3f} t={beta[i+1]/seb[i+1]:6.2f}")
