import numpy as np
from scipy import optimize, special
np.set_printoptions(linewidth=200, precision=4, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
known = ~np.isnan(D["loss"])
y = D["loss"][known]
n = known.sum()

def logit_fit(X, y, l2=0.0, pen_mask=None):
    n, p = X.shape
    if pen_mask is None:
        pen_mask = np.ones(p); pen_mask[0] = 0
    def f(b):
        z = X @ b
        ll = np.sum(y * z - np.logaddexp(0, z))
        return -ll + 0.5 * l2 * np.sum(pen_mask * b * b)
    def g(b):
        z = X @ b
        p_ = special.expit(z)
        return -(X.T @ (y - p_)) + l2 * pen_mask * b
    r = optimize.minimize(f, np.zeros(p), jac=g, method="BFGS")
    b = r.x
    p_ = special.expit(X @ b)
    H = (X * (p_ * (1 - p_))[:, None]).T @ X + l2 * np.diag(pen_mask)
    cov = np.linalg.inv(H)
    return b, np.sqrt(np.diag(cov)), -f(b)

def col(name):
    return D[name][known]

feats = {}
rd = col("response_days"); feats["N01 log2(resp/6) [0.405]"] = np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6, rd) / 6))
feats["N09 resp missing [-0.431]"] = np.isnan(rd).astype(float)
feats["N02 log2(synd/2) [0.916]"] = np.log2(col("syndicate_breadth") / 2)
q = col("sponsor_prior_quartile"); feats["N03 (q-1) per step [0.263]"] = np.where(np.isnan(q), 0.0, q - 1)
feats["N04 q missing vs established [-0.357]"] = np.isnan(q).astype(float)
feats["N05 leverage-5 [0.405]"] = col("leverage") - 5
feats["N07 log(entry/secmed) [1.508]"] = np.log(col("entry_multiple") / col("sector_median_multiple"))
mr = col("management_rollover"); feats["N08 rollover/10 [-0.223]"] = np.where(np.isnan(mr), 0.0, (mr - 35) / 10)
feats["rollover missing"] = np.isnan(mr).astype(float)
feats["N10 log2(days/15) [-0.336]"] = np.log2(col("days_to_decide") / 15)
r = col("deal_to_fund_ratio"); feats["N11 clip((r-.10)/.05,0,2) [0.470]"] = np.clip((r - 0.10) / 0.05, 0, 2)
feats["N12 log2(gp/2) [-0.799]"] = np.log2(col("gp_commitment") / 2)

names = list(feats)
print("== univariate logistic (intercept + one feature), n=%d ==" % n)
for nm in names:
    X = np.column_stack([np.ones(n), feats[nm]])
    b, se, ll = logit_fit(X, y)
    print(f"{nm:42s} b={b[1]:7.3f} se={se[1]:6.3f} z={b[1]/se[1]:6.2f}  mean={feats[nm].mean():6.3f} sd={feats[nm].std():6.3f}")

print("== joint logistic, all note features ==")
X = np.column_stack([np.ones(n)] + [feats[nm] for nm in names])
b, se, ll = logit_fit(X, y)
print("intercept", round(b[0], 3), "ll", round(ll, 2), "null ll", round(np.sum(y*np.log(y.mean()) + (1-y)*np.log(1-y.mean())), 2))
for nm, bi, si in zip(names, b[1:], se[1:]):
    print(f"{nm:42s} b={bi:7.3f} se={si:6.3f} z={bi/si:6.2f}")

# extra features
ex = {}
for s in range(1, 8):
    ex[f"sector{s}"] = (col("sector") == s).astype(float)
for rg in (1, 2):
    ex[f"region{rg}"] = (col("region") == rg).astype(float)
ex["fee1"] = (col("fee_terms") == 1).astype(float); ex["fee2"] = (col("fee_terms") == 2).astype(float)
ex["auction_rounds-2"] = col("auction_rounds") - 2
ex["advisor_tier-2"] = col("advisor_tier") - 2
ex["log(data_room/600)"] = np.log(col("data_room_size") / 600)
ex["deck_pages/20"] = (col("deck_pages") - 60) / 20
ex["site_visits"] = col("site_visits")
ex["board_seats"] = col("board_seats")
g = col("revenue_growth"); ex["growth/10"] = np.where(np.isnan(g), 0.0, (g - 7.5) / 10); ex["growth missing"] = np.isnan(g).astype(float)
m_ = col("ebitda_margin"); ex["margin/10"] = np.where(np.isnan(m_), 0.0, (m_ - 21.5) / 10); ex["margin missing"] = np.isnan(m_).astype(float)
cc = col("customer_concentration"); ex["custconc/10"] = np.where(np.isnan(cc), 0.0, (cc - 14) / 10); ex["custconc missing"] = np.isnan(cc).astype(float)
ct = col("ceo_tenure"); ex["log(ceo_tenure/6)"] = np.where(np.isnan(ct), 0.0, np.log(np.where(np.isnan(ct), 6, ct) / 6)); ex["ceo missing"] = np.isnan(ct).astype(float)
ex["log(age/22)"] = np.log(col("company_age") / 22)
ex["log(emp/870)"] = np.log(col("employees") / 870)
ex["log(entry/11)"] = np.log(col("entry_multiple") / 11)
ex["log(secmed/11)"] = np.log(col("sector_median_multiple") / 11)
ex["year-7"] = (col("year") - 7) / 5
ex["quarter"] = col("quarter") - 2.5
ex["dfr raw*10"] = (r - 0.07) * 10
print("== univariate extras ==")
for nm in ex:
    Xe = np.column_stack([np.ones(n), ex[nm]])
    b1, se1, _ = logit_fit(Xe, y)
    print(f"{nm:28s} b={b1[1]:7.3f} se={se1[1]:6.3f} z={b1[1]/se1[1]:6.2f} mean={ex[nm].mean():6.3f}")
print("== extras added one at a time to the joint note model ==")
for nm in ex:
    Xe = np.column_stack([X, ex[nm]])
    b1, se1, ll1 = logit_fit(Xe, y)
    print(f"{nm:28s} b={b1[-1]:7.3f} se={se1[-1]:6.3f} z={b1[-1]/se1[-1]:6.2f} dLL={ll1-ll:6.2f}")
print("== full joint: notes + all extras ==")
Xf = np.column_stack([X] + [ex[nm] for nm in ex if nm not in ("dfr raw*10",)])
bf, sef, llf = logit_fit(Xf, y)
allnames = ["intercept"] + names + [nm for nm in ex if nm not in ("dfr raw*10",)]
for nm, bi, si in zip(allnames, bf, sef):
    print(f"{nm:42s} b={bi:7.3f} se={si:6.3f} z={bi/si:6.2f}")
print("ll full", round(llf, 2), "ll notes", round(ll, 2))
