"""Multivariate logistic fits on the labelled rows: coefficient, se, z, against the note's log odds ratio.
Facts about the data (no scores)."""
import numpy as np

PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
loss = d["loss"]
K = ~np.isnan(loss)
n = len(loss)


def z0(x):
    return np.where(np.isnan(x), 0.0, x)


F = {}
PRIOR = {}
rd = d["response_days"]
F["resp_log2(days/6)"] = z0(np.log2(rd / 6.0)); PRIOR["resp_log2(days/6)"] = np.log(1.5)
F["no_request"] = np.isnan(rd).astype(float); PRIOR["no_request"] = np.log(0.65)
F["log2(breadth/2)"] = np.log2(d["syndicate_breadth"] / 2.0); PRIOR["log2(breadth/2)"] = np.log(2.5)
q = d["sponsor_prior_quartile"]
F["quartile-1 (0 if first)"] = z0(q - 1.0); PRIOR["quartile-1 (0 if first)"] = np.log(2.2) / 3
F["first_time"] = np.isnan(q).astype(float); PRIOR["first_time"] = np.log(0.7)
F["leverage-5"] = d["leverage"] - 5.0; PRIOR["leverage-5"] = np.log(1.5)
F["premium/log1.25"] = np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25); PRIOR["premium/log1.25"] = np.log(1.4)
ro = d["management_rollover"]
F["(rollover-34)/10"] = z0((ro - 34.0) / 10.0); PRIOR["(rollover-34)/10"] = np.log(0.8)
F["rollover_missing"] = np.isnan(ro).astype(float)
F["-log2(window/15)"] = -np.log2(d["days_to_decide"] / 15.0); PRIOR["-log2(window/15)"] = np.log(1.4)
F["dfr_excess/0.05"] = np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2); PRIOR["dfr_excess/0.05"] = np.log(1.6)
F["log2(gp/2)"] = np.log2(d["gp_commitment"] / 2.0); PRIOR["log2(gp/2)"] = np.log(0.45)
EXTRA = {}
EXTRA["fee_terms"] = d["fee_terms"] - 1.0
EXTRA["site_visits"] = np.minimum(d["site_visits"], 4) - 1.0
EXTRA["board_seats"] = d["board_seats"] - 1.0
EXTRA["auction_rounds"] = d["auction_rounds"] - 2.0
EXTRA["advisor_tier"] = d["advisor_tier"] - 2.0
EXTRA["log2(data_room/630)"] = np.log2(d["data_room_size"] / 630.0)
EXTRA["deck_pages/20"] = (d["deck_pages"] - 63) / 20.0
EXTRA["growth/10"] = z0((d["revenue_growth"] - 7.5) / 10.0)
EXTRA["growth_missing"] = np.isnan(d["revenue_growth"]).astype(float)
EXTRA["margin/10"] = z0((d["ebitda_margin"] - 21.7) / 10.0)
EXTRA["margin_missing"] = np.isnan(d["ebitda_margin"]).astype(float)
EXTRA["conc/10"] = z0((d["customer_concentration"] - 14) / 10.0)
EXTRA["conc_missing"] = np.isnan(d["customer_concentration"]).astype(float)
EXTRA["tenure/5"] = z0((d["ceo_tenure"] - 6.1) / 5.0)
EXTRA["tenure_missing"] = np.isnan(d["ceo_tenure"]).astype(float)
EXTRA["log2(age/22)"] = np.log2(d["company_age"] / 22.0)
EXTRA["log2(emp/870)"] = np.log2(d["employees"] / 870.0)
EXTRA["log(sector_med/11)"] = np.log(d["sector_median_multiple"] / 11.0) / np.log(1.25)
EXTRA["region1"] = (d["region"] == 1).astype(float)
EXTRA["region2"] = (d["region"] == 2).astype(float)


def logit_fit(X, y, ridge=1e-6, pen_mask=None):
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
    cov = np.linalg.inv(H)
    ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    return w, np.sqrt(np.diag(cov)), ll


def report(title, names, X, y, priors):
    w, se, ll = logit_fit(X, y)
    print("== %s == n=%d loglik=%.2f" % (title, len(y), ll))
    print("  %-26s %8s %7s %6s %8s %8s" % ("term", "coef", "se", "z", "note", "(c-n)/se"))
    print("  %-26s %8.3f %7.3f" % ("intercept", w[0], se[0]))
    for i, k in enumerate(names):
        pr = priors.get(k)
        if pr is None:
            print("  %-26s %8.3f %7.3f %6.2f" % (k, w[i + 1], se[i + 1], w[i + 1] / se[i + 1]))
        else:
            print("  %-26s %8.3f %7.3f %6.2f %8.3f %8.2f" % (k, w[i + 1], se[i + 1], w[i + 1] / se[i + 1], pr, (w[i + 1] - pr) / se[i + 1]))
    return w, se, ll


y = loss[K]
names = list(F)
X = np.column_stack([F[k][K] for k in names])
w1, se1, ll1 = report("A. note terms only", names, X, y, PRIOR)

# with year fixed effects
yr = d["year"][K]
YD = np.column_stack([(yr == t).astype(float) for t in range(1, 15)])
w2, se2, ll2 = logit_fit(np.column_stack([X, YD]), y)
print()
print("== B. note terms + year fixed effects == loglik=%.2f" % ll2)
for i, k in enumerate(names):
    print("  %-26s %8.3f %7.3f %6.2f" % (k, w2[i + 1], se2[i + 1], w2[i + 1] / se2[i + 1]))

print()
names2 = names + list(EXTRA)
X2 = np.column_stack([X] + [EXTRA[k][K] for k in EXTRA])
w3, se3, ll3 = report("C. note terms + extras", names2, X2, y, PRIOR)

# sector dummies on top of A
SD = np.column_stack([(d["sector"][K] == s).astype(float) for s in range(1, 8)])
w4, se4, ll4 = logit_fit(np.column_stack([X, SD]), y)
print()
print("== D. note terms + sector dummies (ref software) == loglik=%.2f (A: %.2f; 7 extra df)" % (ll4, ll1))
for s in range(1, 8):
    i = len(names) + s
    print("  sector %d %8.3f %7.3f %6.2f" % (s, w4[i], se4[i], w4[i] / se4[i]))

# N05: leverage in its sample sectors (1, 4, 6) versus the others
print()
sec = d["sector"]
inS = np.isin(sec, [1, 4, 6])
names5 = [k for k in names if k != "leverage-5"] + ["lev_in_N05_sectors(1,4,6)", "lev_other_sectors", "in_N05_sectors"]
X5 = np.column_stack([F[k][K] for k in names if k != "leverage-5"] + [(F["leverage-5"] * inS)[K], (F["leverage-5"] * ~inS)[K], inS[K].astype(float)])
report("E. leverage split by N05 sample sectors", names5, X5, y, PRIOR)
print("  leverage slope by sector (univariate logit):")
for s in range(8):
    m = K & (sec == s)
    ws, ses, _ = logit_fit(F["leverage-5"][m][:, None], loss[m])
    print("    sector %d n=%3d  slope %7.3f (se %.3f)  mean lev %.2f" % (s, m.sum(), ws[1], ses[1], d["leverage"][m].mean()))

# nonlinearity checks for the angle's terms
print()
print("== F. shape checks ==")
gp = d["gp_commitment"]
lg = np.log2(gp / 2.0)
for name, extra in [("gp: add (log2 gp)^2", lg ** 2),
                    ("breadth: add (log2 br)^2", F["log2(breadth/2)"] ** 2),
                    ("resp: add (log2 d)^2 among requests", F["resp_log2(days/6)"] ** 2),
                    ("window: flag >=30 days", (d["days_to_decide"] >= 30).astype(float)),
                    ("dfr: linear log2(dfr/0.06)", np.log2(d["deal_to_fund_ratio"] / 0.06)),
                    ("entry level log(entry/11)/log1.25", np.log(d["entry_multiple"] / 11.0) / np.log(1.25)),
                    ("quartile 4 flag", (q == 4).astype(float)),
                    ("breadth x dfr_excess", F["log2(breadth/2)"] * F["dfr_excess/0.05"]),
                    ]:
    wx, sx, llx = logit_fit(np.column_stack([X, extra[K]]), y)
    print("  %-40s coef %7.3f se %.3f z %5.2f  dLL %.2f" % (name, wx[-1], sx[-1], wx[-1] / sx[-1], llx - ll1))
