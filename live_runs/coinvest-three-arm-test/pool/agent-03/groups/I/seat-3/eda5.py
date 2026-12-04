import numpy as np
from scipy import optimize, special, stats
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
N = len(D["loss"]); known = ~np.isnan(D["loss"])
rd = D["response_days"]; q = D["sponsor_prior_quartile"]; r = D["deal_to_fund_ratio"]
cyc = np.isin(D["sector"], [1, 4, 6]).astype(float)
F = {
 "lresp": np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6, rd) / 6)),
 "respmiss": np.isnan(rd).astype(float),
 "lsynd": np.log2(D["syndicate_breadth"] / 2),
 "qstep": np.where(np.isnan(q), 0.0, q - 1),
 "qmiss": np.isnan(q).astype(float),
 "lev_cyc": (D["leverage"] - 5) * cyc,
 "lev_oth": (D["leverage"] - 5) * (1 - cyc),
 "prem": np.log(D["entry_multiple"] / D["sector_median_multiple"]),
 "dfr": np.clip((r - 0.10) / 0.05, 0, 2),
 "lgp": np.log2(D["gp_commitment"] / 2),
}
names = list(F)
y = D["loss"][known]; mult = D["multiple"][known]; lm = np.log(mult); yr = D["year"][known]
n = known.sum()
X = np.column_stack([np.ones(n)] + [F[k][known] for k in names])
def logit_fit(X, y):
    def f(bb):
        z = X @ bb; return -np.sum(y * z - np.logaddexp(0, z))
    def g(bb):
        return -(X.T @ (y - special.expit(X @ bb)))
    rr = optimize.minimize(f, np.zeros(X.shape[1]), jac=g, method="BFGS"); bb = rr.x
    p_ = special.expit(X @ bb); H = (X * (p_ * (1 - p_))[:, None]).T @ X
    return bb, np.sqrt(np.diag(np.linalg.inv(H))), -f(bb)
print("binary logistic of 1[multiple < c] at several c (same betas expected under proportional odds):")
print("   c   share " + " ".join(f"{k:>14s}" for k in names))
for c in [0.6, 0.75, 0.9, 1.0, 1.15, 1.35, 1.6, 2.0, 2.6, 3.5]:
    t = (mult < c).astype(float)
    b, se, ll = logit_fit(X, t)
    print(f"{c:5.2f} {t.mean():5.2f} " + " ".join(f"{bi:6.2f}({si:4.2f})  " for bi, si in zip(b[1:], se[1:])))
# location model MLE with normal / logistic / t errors
def loc_fit(dist):
    p = X.shape[1]
    def f(par):
        b = par[:p]; s = np.exp(par[p]); z = (lm - X @ b) / s
        if dist == "normal": lp = stats.norm.logpdf(z)
        elif dist == "logistic": lp = stats.logistic.logpdf(z)
        else: lp = stats.t.logpdf(z, df=np.exp(par[p + 1]) + 2)
        return -(lp.sum() - n * np.log(s))
    x0 = np.zeros(p + (2 if dist == "t" else 1)); x0[0] = lm.mean(); x0[p] = np.log(0.5)
    rr = optimize.minimize(f, x0, method="BFGS")
    return rr.x, -rr.fun
for dist in ["normal", "logistic", "t"]:
    par, ll = loc_fit(dist)
    p = X.shape[1]; s = np.exp(par[p])
    extra = (" df=%.2f" % (np.exp(par[p + 1]) + 2)) if dist == "t" else ""
    print(f"location model {dist:8s}: loglik {ll:8.2f} scale {s:.3f}{extra}  coefs/(-s): " + " ".join(f"{k}={-bi/s:.2f}" for k, bi in zip(names, par[1:p])) + f"  implied logit intercept {-par[0]/s:.2f}")
par, ll = loc_fit("logistic"); p = X.shape[1]; s = np.exp(par[p])
z = (lm - X @ par[:p]) / s
pit = stats.logistic.cdf(z)
print("PIT deciles under logistic location model (expect 57 each):", np.histogram(pit, bins=10, range=(0, 1))[0])
ploss = stats.logistic.cdf((0 - X @ par[:p]) / s)
print("implied P(loss) mean %.3f vs obs %.3f; loglik of loss %.2f" % (ploss.mean(), y.mean(), np.sum(y * np.log(ploss) + (1 - y) * np.log(1 - ploss))))
# extras with continuous target (OLS), one at a time
ex = {}
for sct in range(8): ex[f"sector{sct}"] = (D["sector"] == sct).astype(float)
for rg in (0, 1, 2): ex[f"region{rg}"] = (D["region"] == rg).astype(float)
for ft in (0, 1, 2): ex[f"fee{ft}"] = (D["fee_terms"] == ft).astype(float)
ex["auction"] = D["auction_rounds"] - 2; ex["advisor"] = D["advisor_tier"] - 2
ex["ldataroom"] = np.log(D["data_room_size"] / 600); ex["deck/20"] = (D["deck_pages"] - 60) / 20
ex["site"] = D["site_visits"]; ex["board"] = D["board_seats"]
g = D["revenue_growth"]; ex["growth/10"] = np.where(np.isnan(g), 0.0, (g - 7.5) / 10); ex["growthmiss"] = np.isnan(g).astype(float)
mg = D["ebitda_margin"]; ex["margin/10"] = np.where(np.isnan(mg), 0.0, (mg - 21.5) / 10); ex["marginmiss"] = np.isnan(mg).astype(float)
cc = D["customer_concentration"]; ex["cc/10"] = np.where(np.isnan(cc), 0.0, (cc - 14) / 10); ex["ccmiss"] = np.isnan(cc).astype(float)
ct = D["ceo_tenure"]; ex["lceo"] = np.where(np.isnan(ct), 0.0, np.log(np.where(np.isnan(ct), 6, ct) / 6)); ex["ceomiss"] = np.isnan(ct).astype(float)
mr = D["management_rollover"]; ex["roll/10"] = np.where(np.isnan(mr), 0.0, (mr - 35) / 10); ex["rollmiss"] = np.isnan(mr).astype(float)
ex["lage"] = np.log(D["company_age"] / 22); ex["lemp"] = np.log(D["employees"] / 870)
ex["lentry"] = np.log(D["entry_multiple"] / 11); ex["lsecmed"] = np.log(D["sector_median_multiple"] / 11)
ex["ldays"] = np.log2(D["days_to_decide"] / 15); ex["rawdfr*10"] = (r - 0.07) * 10; ex["year/5"] = (D["year"] - 7) / 5; ex["quarter"] = D["quarter"] - 2.5
ex["lresp^2"] = F["lresp"] ** 2; ex["lsynd^2"] = F["lsynd"] ** 2; ex["lgp^2"] = F["lgp"] ** 2; ex["prem^2"] = F["prem"] ** 2; ex["lev^2"] = (D["leverage"] - 5) ** 2
ex["prem*lev"] = F["prem"] * (D["leverage"] - 5); ex["lsynd*lgp"] = F["lsynd"] * F["lgp"]; ex["lsynd*lresp"] = F["lsynd"] * F["lresp"]
ex["prem>0"] = np.maximum(F["prem"], 0); ex["synd==1"] = (D["syndicate_breadth"] == 1).astype(float)
ex["q2"] = (q == 2).astype(float); ex["q3"] = (q == 3).astype(float); ex["q4"] = (q == 4).astype(float)
for sct in range(8): ex[f"lev*sector{sct}"] = (D["leverage"] - 5) * (D["sector"] == sct)
b0, *_ = np.linalg.lstsq(X, lm, rcond=None); rss0 = np.sum((lm - X @ b0) ** 2)
print("extras, OLS on log multiple (added one at a time to the 10-feature model): coef (se) t | and logistic z")
for k, v in ex.items():
    Xe = np.column_stack([X, v[known]])
    if np.linalg.matrix_rank(Xe) < Xe.shape[1]:
        print(f"  {k:14s} collinear"); continue
    be, *_ = np.linalg.lstsq(Xe, lm, rcond=None); res = lm - Xe @ be
    s2 = res @ res / (n - Xe.shape[1]); se = np.sqrt(s2 * np.linalg.inv(Xe.T @ Xe)[-1, -1])
    bl, sel, _ = logit_fit(Xe, y)
    flag = " <--" if abs(be[-1] / se) > 2 else ""
    print(f"  {k:14s} {be[-1]:7.3f} ({se:.3f}) t={be[-1]/se:6.2f} | logit {bl[-1]:6.2f} z={bl[-1]/sel[-1]:5.2f}{flag}")
