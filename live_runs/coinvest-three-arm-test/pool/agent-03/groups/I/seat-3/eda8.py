import numpy as np
from scipy import optimize, special, stats
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load("<problem>/data/public/train.npz")
D = {k: d[k].astype(float) for k in d.files}
N = len(D["loss"]); known = ~np.isnan(D["loss"])
rd = D["response_days"]; q = D["sponsor_prior_quartile"]; r = D["deal_to_fund_ratio"]
cyc = np.isin(D["sector"], [1, 4, 6]).astype(float)
cols = [np.where(np.isnan(rd), 0.0, np.log2(np.where(np.isnan(rd), 6, rd) / 6)), np.isnan(rd).astype(float), np.log2(D["syndicate_breadth"] / 2), np.where(np.isnan(q), 0.0, q - 1), np.isnan(q).astype(float),
        (D["leverage"] - 5) * cyc, (D["leverage"] - 5) * (1 - cyc), np.log(D["entry_multiple"] / D["sector_median_multiple"]), np.clip((r - 0.10) / 0.05, 0, 2), np.log2(D["gp_commitment"] / 2)]
cols += [(D["sector"] == s).astype(float) for s in range(1, 8)]
Xall = np.column_stack([np.ones(N)] + cols)
X = Xall[known]; y = D["loss"][known]; lm = np.log(D["multiple"][known]); n = known.sum(); yr = D["year"][known]
def rss(Xm, t):
    b, *_ = np.linalg.lstsq(Xm, t, rcond=None); res = t - Xm @ b; return res @ res
def logit_ll(Xm, y):
    def f(bb):
        z = Xm @ bb; return -np.sum(y * z - np.logaddexp(0, z))
    def g(bb):
        return -(Xm.T @ (y - special.expit(Xm @ bb)))
    return -optimize.minimize(f, np.zeros(Xm.shape[1]), jac=g, method="BFGS").fun
rss0 = rss(X, lm); ll0 = logit_ll(X, y); p0 = X.shape[1]
def test(name, Z):
    Z = Z[known] if Z.shape[0] == N else Z
    Xe = np.column_stack([X, Z]); k = Xe.shape[1] - p0
    if np.linalg.matrix_rank(Xe) < Xe.shape[1]:
        print(f"  {name:34s} collinear"); return
    r1 = rss(Xe, lm); Fv = ((rss0 - r1) / k) / (r1 / (n - Xe.shape[1])); pF = 1 - stats.f.cdf(Fv, k, n - Xe.shape[1])
    l1 = logit_ll(Xe, y); pL = 1 - stats.chi2.cdf(2 * (l1 - ll0), k)
    flag = " <--" if min(pF, pL) < 0.01 else ""
    print(f"  {name:34s} df={k} OLS F={Fv:5.2f} p={pF:.4f} | logit LR={2*(l1-ll0):5.2f} p={pL:.4f}{flag}")
print("base model: 10 note features + sector dummies. Tests of additions (continuous target | binary target):")
num = ["days_to_decide", "data_room_size", "deck_pages", "site_visits", "board_seats", "management_rollover", "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure", "company_age", "employees", "entry_multiple", "sector_median_multiple", "leverage", "deal_to_fund_ratio", "gp_commitment", "syndicate_breadth", "response_days", "auction_rounds", "advisor_tier", "fee_terms", "region", "quarter"]
for k in num:
    v = D[k]; miss = np.isnan(v)
    qs = np.nanquantile(v, [0.2, 0.4, 0.6, 0.8]); qs = np.unique(qs)
    b = np.searchsorted(qs, np.where(miss, np.nanmedian(v), v), side="right")
    lv = [u for u in np.unique(b)]
    Z = np.column_stack([(b == u) & ~miss for u in lv[1:]] + ([miss] if miss.any() else [])).astype(float)
    # drop empty/constant columns
    Z = Z[:, [j for j in range(Z.shape[1]) if 5 < Z[known][:, j].sum() < n - 5]]
    if Z.shape[1] == 0: continue
    test(k + " (quintile bins" + ("+miss" if miss.any() else "") + ")", Z)
# deal flow proxies
per = D["period"]
cnt_q = np.array([(per == p).sum() for p in per], float)
trail4 = np.array([((per < p) & (per >= p - 4)).sum() for p in per], float)
trail8 = np.array([((per < p) & (per >= p - 8)).sum() for p in per], float)
test("deals in the quarter", cnt_q[:, None]); test("deals in trailing 4 quarters", trail4[:, None]); test("deals in trailing 8 quarters", trail8[:, None])
# sector heat: sector median multiple vs the sector's trailing mean (prior years only)
sec = D["sector"]; yrA = D["year"]; sm = D["sector_median_multiple"]
heat = np.zeros(N); heat_all = np.zeros(N)
for i in range(N):
    m = (sec == sec[i]) & (yrA < yrA[i])
    heat[i] = np.log(sm[i] / sm[m].mean()) if m.any() else 0.0
    m2 = (yrA < yrA[i])
    heat_all[i] = np.log(sm[yrA == yrA[i]].mean() / sm[m2].mean()) if m2.any() else 0.0
test("sector heat (secmed vs own past)", heat[:, None]); test("market heat (year mean secmed vs past)", heat_all[:, None])
test("log secmed", np.log(sm / 11)[:, None])
# year-level: mean of features by year as proxies (leverage level, breadth level)
for k in ["leverage", "syndicate_breadth", "entry_multiple", "gp_commitment", "days_to_decide"]:
    ym = np.array([D[k][(per < p) & (per >= p - 4)].mean() if ((per < p) & (per >= p - 4)).any() else np.nan for p in per])
    ym = np.where(np.isnan(ym), np.nanmean(ym), ym)
    test("trailing-4q mean of " + k, ym[:, None])
# selected interactions among main features
names = ["lresp", "respmiss", "lsynd", "qstep", "qmiss", "lev_cyc", "lev_oth", "prem", "dfr", "lgp"]
Fm = {nm: Xall[:, 1 + i] for i, nm in enumerate(names)}
lev = D["leverage"] - 5
pairs = [("lsynd", "lgp"), ("lsynd", "prem"), ("lgp", "prem"), ("lsynd", "respmiss"), ("lgp", "respmiss"), ("prem", "respmiss"), ("qstep", "lgp"), ("qstep", "lsynd"), ("qstep", "prem"), ("lresp", "lgp"), ("lresp", "prem"), ("qmiss", "lsynd"), ("qmiss", "lgp"), ("qmiss", "prem")]
for a, b in pairs:
    test(f"{a} x {b}", (Fm[a] * Fm[b])[:, None])
test("lev x prem", (lev * Fm["prem"])[:, None]); test("lev x lsynd", (lev * Fm["lsynd"])[:, None]); test("lev x lgp", (lev * Fm["lgp"])[:, None])
fee = D["fee_terms"]
test("fee dummies", np.column_stack([fee == 1, fee == 2]).astype(float))
test("fee x lsynd", np.column_stack([(fee == 1) * Fm["lsynd"], (fee == 2) * Fm["lsynd"]]))
