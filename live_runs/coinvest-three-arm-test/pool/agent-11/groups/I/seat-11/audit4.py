"""Data audit 4: after the note signals, is anything left in the other fields? Uses the residual of
log multiple (more power than the binary loss). Quartile-bin F-tests per field, missing flags,
sponsor record. ~30 tests: only p < 0.0017 would survive a Bonferroni correction at 5%."""
import sys
import numpy as np
from scipy import stats

D = np.load(sys.argv[1])
d = {k: D[k] for k in D.files}
known = ~np.isnan(d["loss"])
y = d["loss"][known]
lm = np.log(d["multiple"][known])


def nz(x, fill=0.0):
    return np.where(np.isnan(x), fill, x)


rd = d["response_days"]; asked = ~np.isnan(rd)
q = d["sponsor_prior_quartile"]; has = ~np.isnan(q)
roll = d["management_rollover"]
F = [np.where(asked, np.log2(nz(rd, 6.0) / 6.0), 0.0), (~asked).astype(float), np.log2(d["syndicate_breadth"] / 2.0),
     np.where(has, (nz(q, 2.5) - 2.5) / 3.0, 0.0), (~has).astype(float), d["leverage"] - 5.0,
     np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25), nz(roll, np.nanmean(roll)) / 10.0,
     -np.log2(d["days_to_decide"] / 15.0), (np.clip(d["deal_to_fund_ratio"], 0.10, 0.20) - 0.10) / 0.05,
     np.log2(d["gp_commitment"] / 2.0)]
X = np.column_stack([np.ones(len(d["loss"]))] + F)[known]
yr = d["year"][known]
Yd = np.column_stack([(yr == s).astype(float) for s in range(1, 15)])
XY = np.column_stack([X, Yd])                       # note signals + year dummies


def rss(A, t):
    b, *_ = np.linalg.lstsq(A, t, rcond=None)
    r = t - A @ b
    return float(r @ r), A.shape[1]


base_rss, base_k = rss(XY, lm)
n = len(lm)
print("n %d ; base model = note signals + year dummies ; residual sd %.4f" % (n, np.sqrt(base_rss / (n - base_k))))


def ftest(extra, label):
    A = np.column_stack([XY, extra])
    r1, k1 = rss(A, lm)
    df1 = np.linalg.matrix_rank(A) - np.linalg.matrix_rank(XY)
    if df1 <= 0:
        print("%-34s (no new column)" % label); return
    Fv = ((base_rss - r1) / df1) / (r1 / (n - np.linalg.matrix_rank(A)))
    p = 1 - stats.f.cdf(Fv, df1, n - np.linalg.matrix_rank(A))
    print("%-34s df %d  F %.2f  p %.4f" % (label, df1, Fv, p))


def bins(x, nb=4):
    xk = x[known]
    ok = ~np.isnan(xk)
    qs = np.unique(np.quantile(xk[ok], np.linspace(0, 1, nb + 1)[1:-1]))
    idx = np.where(ok, np.searchsorted(qs, np.where(ok, xk, 0.0), side="right"), -1)
    cols = [(idx == j).astype(float) for j in range(1, len(qs) + 1)]
    if (~ok).any():
        cols.append((~ok).astype(float))
    return np.column_stack(cols), idx


print("\n== quartile bins of each remaining field (missing = own bin), F-test on residual log multiple")
for k in ["fee_terms", "auction_rounds", "advisor_tier", "data_room_size", "deck_pages", "site_visits", "board_seats",
          "revenue_growth", "ebitda_margin", "customer_concentration", "ceo_tenure", "company_age", "employees",
          "region", "sector", "quarter", "entry_multiple", "sector_median_multiple", "deal_to_fund_ratio", "leverage",
          "gp_commitment", "syndicate_breadth", "days_to_decide", "response_days", "management_rollover"]:
    x = d[k].astype(float)
    if k in ("sector", "region", "fee_terms", "auction_rounds", "advisor_tier", "board_seats", "quarter"):
        u = np.unique(x[known])
        E = np.column_stack([(x[known] == v).astype(float) for v in u[1:]])
    else:
        E, _ = bins(x)
    ftest(E, k)

print("\n== leverage by the sectors of note N05 (industrials, consumer discretionary, energy and materials)")
cyc = np.isin(d["sector"], [1, 4, 6])[known].astype(float)
lev = (d["leverage"] - 5.0)[known]
ftest(np.column_stack([lev * cyc]), "leverage x cyclical")
ftest(np.column_stack([lev * cyc, cyc]), "leverage x cyclical + cyclical")
A = np.column_stack([XY, lev * cyc, cyc]); b, *_ = np.linalg.lstsq(A, lm, rcond=None)
print("  OLS: leverage (other sectors) %+.4f ; extra in cyclical %+.4f ; cyclical level %+.4f" % (b[6], b[-2], b[-1]))

print("\n== sponsor record known at the decision quarter (residual of log multiple from note model, no year dummies)")
b0, *_ = np.linalg.lstsq(X, lm, rcond=None)
res_all = np.full(len(d["loss"]), np.nan); res_all[known] = lm - X @ b0
sp = d["sponsor"]; per = d["period"]
pm = np.zeros(len(sp)); pn = np.zeros(len(sp))
for i in range(len(sp)):
    m = (sp == sp[i]) & known & (per + 20 <= per[i])
    pn[i] = m.sum(); pm[i] = np.nansum(res_all[m])
for kk in (2.0, 5.0):
    shr = (pm / (pn + kk))[known]
    ftest(shr[:, None], "sponsor past mean residual (k=%.0f)" % kk)
    A = np.column_stack([XY, shr]); b, *_ = np.linalg.lstsq(A, lm, rcond=None)
    print("  slope %+.3f ; sd of feature %.4f ; deals with any record %d" % (b[-1], shr.std(), int((pn[known] > 0).sum())))
cnt = np.array([((sp == sp[i]) & (per < per[i])).sum() for i in range(len(sp))], float)[known]
ftest(np.log1p(cnt)[:, None], "log1p(deals offered by sponsor)")
A = np.column_stack([XY, np.log1p(cnt)]); b, *_ = np.linalg.lstsq(A, lm, rcond=None)
print("  slope %+.4f" % b[-1])
first = (cnt == 0).astype(float)
ftest(first[:, None], "sponsor's first offer")

print("\n== latent single index? logit of loss on the OLS index, then add the signals")
from scipy.optimize import minimize
def logit_ll(A, t):
    def f(v):
        z = A @ v
        return np.sum(np.logaddexp(0, z) - t * z), A.T @ (1 / (1 + np.exp(-z)) - t)
    r = minimize(f, np.zeros(A.shape[1]), jac=True, method="BFGS")
    return -r.fun, r.x
idx = X[:, 1:] @ b0[1:]
l1, v1 = logit_ll(np.column_stack([np.ones(n), idx]), y)
l2, v2 = logit_ll(X, y)
print("loglik: index only (2 par) %.3f ; all 11 signals free (12 par) %.3f ; LR %.2f on 10 df ; index coefficient %+.3f" % (l1, l2, 2 * (l2 - l1), v1[1]))
