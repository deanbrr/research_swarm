"""More facts about the labelled rows (no scores):
(a) does a sponsor's earlier record add to the note terms?  (b) log(multiple) as a richer target
(c) correlations among conduct fields  (d) stability of the main coefficients across halves of time."""
import numpy as np
from scipy import stats

PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
loss = d["loss"]
K = ~np.isnan(loss)


def z0(x):
    return np.where(np.isnan(x), 0.0, x)


rd = d["response_days"]
q = d["sponsor_prior_quartile"]
ro = d["management_rollover"]
F = {
    "resp": z0(np.log2(rd / 6.0)),
    "no_request": np.isnan(rd).astype(float),
    "breadth": np.log2(d["syndicate_breadth"] / 2.0),
    "quartile": z0(q - 1.0),
    "first_time": np.isnan(q).astype(float),
    "leverage": d["leverage"] - 5.0,
    "premium": np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25),
    "rollover": z0((ro - 34.0) / 10.0),
    "window": -np.log2(d["days_to_decide"] / 15.0),
    "dfr_excess": np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2),
    "gp": np.log2(d["gp_commitment"] / 2.0),
}
names = list(F)
Xall = np.column_stack([F[k] for k in names])


def logit_fit(X, y, ridge=1e-6):
    Xb = np.column_stack([np.ones(len(y)), X])
    w = np.zeros(Xb.shape[1])
    P = np.eye(Xb.shape[1]) * ridge
    P[0, 0] = 0
    for _ in range(100):
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (y - p) - P @ w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + P
        step = np.linalg.solve(H, g)
        w = w + step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-Xb @ w))
    H = (Xb * (p * (1 - p))[:, None]).T @ Xb + P
    ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    return w, np.sqrt(np.diag(np.linalg.inv(H))), ll, p


y = loss[K]
X = Xall[K]
w, se, ll, p = logit_fit(X, y)
res = np.full(len(loss), np.nan)
res[K] = y - p

print("== (a) sponsor's earlier record ==")
sp = d["sponsor"]
per = d["period"]
prev_n = np.zeros(len(loss))
prev_res = np.zeros(len(loss))
prev_raw = np.zeros(len(loss))
for i in range(len(loss)):
    m = (sp == sp[i]) & K & (per + 20 <= per[i])
    prev_n[i] = m.sum()
    if m.sum() > 0:
        prev_res[i] = res[m].sum()
        prev_raw[i] = (loss[m] - 0.314).sum()
for kshr in (2.0, 5.0, 10.0):
    f = prev_res / (prev_n + kshr)
    wx, sx, llx, _ = logit_fit(np.column_stack([X, f[K]]), y)
    print("  shrunk earlier residual mean (k=%g): coef %.3f se %.3f z %.2f dLL %.2f" % (kshr, wx[-1], sx[-1], wx[-1] / sx[-1], llx - ll))
f = prev_raw / (prev_n + 5.0)
wx, sx, llx, _ = logit_fit(np.column_stack([X, f[K]]), y)
print("  shrunk earlier raw loss-rate excess (k=5): coef %.3f se %.3f z %.2f dLL %.2f" % (wx[-1], sx[-1], wx[-1] / sx[-1], llx - ll))
print("  labelled rows with >=1 earlier known outcome of the same sponsor: %d of %d" % ((prev_n[K] > 0).sum(), K.sum()))
# within-sponsor clustering of residuals (all labelled, not time ordered): one-way variance ratio
ss = [res[K & (sp == s)] for s in np.unique(sp[K]) if (K & (sp == s)).sum() >= 3]
print("  one-way ANOVA of logit residuals by sponsor (>=3 deals, %d sponsors): F=%.3f p=%.3f" % ((len(ss),) + tuple(stats.f_oneway(*ss))))
ss = [res[K & (d["sector"] == s)] for s in range(8)]
print("  one-way ANOVA of logit residuals by sector: F=%.3f p=%.3f" % tuple(stats.f_oneway(*ss)))
ss = [res[K & (d["year"] == s)] for s in range(15)]
print("  one-way ANOVA of logit residuals by year: F=%.3f p=%.3f" % tuple(stats.f_oneway(*ss)))
yrm = np.array([res[K & (d["year"] == s)].mean() for s in range(15)])
print("  yearly mean residual:", " ".join("%.3f" % v for v in yrm))
print("  lag-1 autocorr of yearly mean residual: %.3f ; lag-5: %.3f" % (np.corrcoef(yrm[:-1], yrm[1:])[0, 1], np.corrcoef(yrm[:-5], yrm[5:])[0, 1]))

print()
print("== (b) log(multiple) as target ==")
lm = np.log(d["multiple"][K])
print("  log multiple: mean %.3f sd %.3f skew %.3f kurt %.3f ; share<0 %.3f" % (lm.mean(), lm.std(), stats.skew(lm), stats.kurtosis(lm), (lm < 0).mean()))
Xb = np.column_stack([np.ones(len(lm)), X])
beta, *_ = np.linalg.lstsq(Xb, lm, rcond=None)
r = lm - Xb @ beta
s2 = r @ r / (len(lm) - Xb.shape[1])
cov = s2 * np.linalg.inv(Xb.T @ Xb)
print("  OLS of log multiple on note terms: resid sd %.3f, R2 %.3f" % (np.sqrt(s2), 1 - r.var() / lm.var()))
print("  %-12s %8s %7s %6s | logit z" % ("term", "coef", "se", "t"))
for i, k in enumerate(names):
    print("  %-12s %8.3f %7.3f %6.2f | %6.2f" % (k, beta[i + 1], np.sqrt(cov[i + 1, i + 1]), beta[i + 1] / np.sqrt(cov[i + 1, i + 1]), w[i + 1] / se[i + 1]))
print("  resid skew %.3f kurt %.3f ; corr(|resid|, fitted) %.3f" % (stats.skew(r), stats.kurtosis(r), np.corrcoef(np.abs(r), Xb @ beta)[0, 1]))
# does the multiple carry more than the loss flag? loss-conditional distribution
print("  log multiple | loss=1: mean %.3f sd %.3f ; | loss=0: mean %.3f sd %.3f" % (lm[y == 1].mean(), lm[y == 1].std(), lm[y == 0].mean(), lm[y == 0].std()))
# add_ons relation (post-decision, cannot be used for current deals)
ao = d["add_ons"][K]
print("  add_ons: mean %.2f; corr with loss %.3f; corr with log multiple %.3f" % (ao.mean(), np.corrcoef(ao, y)[0, 1], np.corrcoef(ao, lm)[0, 1]))

print()
print("== (c) correlations among conduct fields (all 773 rows) ==")
C = {
    "resp": np.log2(rd / 6.0), "no_req": np.isnan(rd).astype(float), "breadth": F["breadth"], "window": F["window"],
    "gp": F["gp"], "dfr": np.log(d["deal_to_fund_ratio"]), "rounds": d["auction_rounds"].astype(float),
    "fee": d["fee_terms"].astype(float), "visits": d["site_visits"].astype(float), "board": d["board_seats"].astype(float),
    "dataroom": np.log(d["data_room_size"]), "deck": d["deck_pages"].astype(float), "lev": d["leverage"],
    "prem": F["premium"], "quart": q, "first": np.isnan(q).astype(float), "emp": np.log(d["employees"]),
}
cn = list(C)
print("  pairs with |corr| >= 0.12:")
for i in range(len(cn)):
    for j in range(i + 1, len(cn)):
        a, b = C[cn[i]], C[cn[j]]
        ok = ~np.isnan(a) & ~np.isnan(b)
        if ok.sum() > 30 and a[ok].std() > 0 and b[ok].std() > 0:
            c = np.corrcoef(a[ok], b[ok])[0, 1]
            if abs(c) >= 0.12:
                print("    %-9s %-9s %6.3f (n=%d)" % (cn[i], cn[j], c, ok.sum()))

print()
print("== (d) stability: note-term logit on years 0-7 vs years 8-14 ==")
yr = d["year"][K]
wa, sa, _, _ = logit_fit(X[yr <= 7], y[yr <= 7])
wb, sb, _, _ = logit_fit(X[yr >= 8], y[yr >= 8])
print("  n early %d, late %d" % ((yr <= 7).sum(), (yr >= 8).sum()))
for i, k in enumerate(names):
    print("  %-12s early %7.3f (%.3f)  late %7.3f (%.3f)" % (k, wa[i + 1], sa[i + 1], wb[i + 1], sb[i + 1]))
