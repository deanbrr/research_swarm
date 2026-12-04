"""The weak notes and un-noted terms seen through the log multiple (OLS, years 0-14). Coefficients only.
Implied log-odds = -(coefficient) * 2.78 (slope of the loss logit on the OLS index, explore4.txt)."""
import numpy as np
PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
known = ~np.isnan(d["loss"]); y = d["loss"][known]; N = int(known.sum())
col = lambda n: d[n][known].astype(float)
year = col("year"); ones = np.ones(N)
rd = col("response_days"); rd_miss = np.isnan(rd).astype(float)
rd_log = np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6.0, rd) / 6.0))
syn = np.log2(col("syndicate_breadth") / 2.0)
q = col("sponsor_prior_quartile"); q_miss = np.isnan(q).astype(float)
q_lin = np.where(np.isnan(q), 0.5, (np.where(np.isnan(q), 1.0, q) - 1.0) / 3.0)
sec = col("sector"); cyc = np.isin(sec, [1, 4, 6]).astype(float)
lev = col("leverage") - 5.0
rel = np.log(col("entry_multiple") / col("sector_median_multiple")) / np.log(1.25)
gp = np.log2(col("gp_commitment") / 2.0)
dtf = col("deal_to_fund_ratio"); hinge = np.clip(dtf - 0.10, 0, 0.10) / 0.05
mr = col("management_rollover"); mr10 = np.where(np.isnan(mr), 0.0, (np.where(np.isnan(mr), 35.0, mr) - 35.0) / 10.0)
halv = -np.log2(col("days_to_decide") / 15.0)
allsp, allper = d["sponsor"], d["period"]; idx = np.where(known)[0]
c8 = np.array([((allsp == allsp[i]) & (allper < allper[i]) & (allper >= allper[i] - 8)).sum() for i in idx])
lm = np.log(col("multiple"))
names = ["const", "resp log2", "resp missing", "synd log2", "quartile lin", "q missing", "lev in cyc", "relprice", "gp log2"]
Xc = np.c_[ones, rd_log, rd_miss, syn, q_lin, q_miss, lev * cyc, rel, gp]
def ols(X, yv, nm, label):
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    r = yv - X @ coef; s2 = (r ** 2).sum() / (len(yv) - X.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * s2)
    print(f"-- {label}: n={len(yv)} resid sd={np.sqrt(s2):.3f}")
    for i, k in enumerate(nm):
        print(f"   {k:30s} b={coef[i]:+.4f} se={se[i]:.4f} t={coef[i]/se[i]:+.2f} implied log-odds={-2.78*coef[i]:+.3f} (se {2.78*se[i]:.3f})")
    return coef, se
ols(Xc, lm, names, "core")
extra = {"fund-share hinge (N11)": hinge, "window halvings (N10)": halv, "rollover /10 (N08)": mr10, "lev in rest": lev * (1 - cyc), "q4 bottom step": (q == 4).astype(float),
         "q1 top step": (q == 1).astype(float), "sector 0": (sec == 0).astype(float), "sector 3": (sec == 3).astype(float), "log1p(offers last 8q)": np.log1p(c8),
         "no offer in last 8q": (c8 == 0).astype(float), "fee_terms==1": (col("fee_terms") == 1).astype(float), "auction_rounds-2": col("auction_rounds") - 2,
         "synd>=6": (col("syndicate_breadth") >= 6).astype(float), "resp log2 squared": rd_log ** 2}
print("-- each extra term added alone to the core (log multiple):")
for k, x in extra.items():
    X = np.c_[Xc, x]
    coef, *_ = np.linalg.lstsq(X, lm, rcond=None)
    r = lm - X @ coef; s2 = (r ** 2).sum() / (N - X.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * s2)
    print(f"   {k:30s} b={coef[-1]:+.4f} se={se[-1]:.4f} t={coef[-1]/se[-1]:+.2f} implied log-odds={-2.78*coef[-1]:+.3f} (se {2.78*se[-1]:.3f})")
S = np.c_[[(sec == s).astype(float) for s in range(1, 8)]].T
X = np.c_[Xc, S]; coef, *_ = np.linalg.lstsq(X, lm, rcond=None); r1 = lm - X @ coef
coef0, *_ = np.linalg.lstsq(Xc, lm, rcond=None); r0 = lm - Xc @ coef0
F = ((r0 ** 2).sum() - (r1 ** 2).sum()) / 7 / ((r1 ** 2).sum() / (N - X.shape[1]))
print(f"-- sector dummies in the log-multiple regression: F(7,{N - X.shape[1]}) = {F:.2f}; coefficients vs sector 0: " + " ".join(f"{c:+.3f}" for c in coef[-7:]))
YD = np.c_[[(year == v).astype(float) for v in range(1, 15)]].T
X = np.c_[Xc, YD]; coefy, *_ = np.linalg.lstsq(X, lm, rcond=None); r2 = lm - X @ coefy
F = ((r0 ** 2).sum() - (r2 ** 2).sum()) / 14 / ((r2 ** 2).sum() / (N - X.shape[1]))
print(f"-- year dummies in the log-multiple regression: F(14,{N - X.shape[1]}) = {F:.2f}")
