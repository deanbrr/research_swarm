"""In-sample logistic associations on the 570 resolved deals: every cue, alone and jointly,
with and without year fixed effects; note-implied coefficients alongside."""
import numpy as np
from feat import load, features, logit_fit, year_dummies

d = load()
f = features(d)
loss = d["loss"].astype(float)
known = ~np.isnan(loss)
year = d["year"]
y = loss[known]
yrs = np.arange(15)
YD = year_dummies(year[known], yrs)
ones = np.ones((known.sum(), 1))

LOG = np.log
note = {
    "x_resp": LOG(1.5), "f_noreq": LOG(0.65), "x_synd": LOG(2.5), "x_quart": LOG(2.2) / 3, "f_first": LOG(0.7),
    "x_lev": LOG(1.5), "x_prem": LOG(1.4), "x_roll": LOG(0.8), "x_dtd": -LOG(1.4), "x_d2f": LOG(1.6), "x_gp": LOG(0.45),
}
names = ["f_noreq", "x_resp", "f_first", "x_quart", "x_synd", "x_lev", "x_prem", "x_roll", "f_roll", "x_dtd", "x_d2f", "x_gp",
         "x_growth", "f_growth", "x_margin", "f_margin", "x_conc", "f_conc", "x_tenure", "f_tenure", "U",
         "x_fee", "x_auct", "x_adv", "x_room", "x_deck", "x_site", "x_board", "x_age", "x_emp", "x_emult", "x_smed", "x_d2f_lin"]

print("UNIVARIATE (one cue + intercept; and one cue + year dummies). coef (se) z | note-implied coef")
for nm in names:
    x = f[nm][known][:, None]
    b1, s1, _ = logit_fit(np.hstack([ones, x]), y)
    b2, s2, _ = logit_fit(np.hstack([YD, x]), y)
    nt = f"{note[nm]:+.3f}" if nm in note else "   -  "
    print(f"  {nm:10s} plain {b1[1]:+.3f} ({s1[1]:.3f}) z={b1[1]/s1[1]:+5.2f} | yearFE {b2[-1]:+.3f} ({s2[-1]:.3f}) z={b2[-1]/s2[-1]:+5.2f} | note {nt}")

print()
joint = ["f_noreq", "x_resp", "f_first", "x_quart", "x_synd", "x_lev", "x_prem", "x_roll", "f_roll", "x_dtd", "x_d2f", "x_gp",
         "x_growth", "f_growth", "x_margin", "f_margin", "x_conc", "f_conc", "x_tenure", "f_tenure",
         "x_fee", "x_auct", "x_adv", "x_room", "x_deck", "x_site", "x_board", "x_age", "x_emp"]
X = np.stack([f[nm][known] for nm in joint], axis=1)
for label, base in [("plain", ones), ("yearFE", YD)]:
    XX = np.hstack([base, X])
    b, s, ll = logit_fit(XX, y, prior_prec=np.r_[np.zeros(base.shape[1]), np.full(X.shape[1], 1e-6)])
    print(f"JOINT ({label}) loglik={ll:.2f}")
    k0 = base.shape[1]
    for j, nm in enumerate(joint):
        nt = f"{note[nm]:+.3f}" if nm in note else "   -  "
        print(f"  {nm:10s} {b[k0+j]:+.3f} ({s[k0+j]:.3f}) z={b[k0+j]/s[k0+j]:+5.2f} | note {nt}")
    print()

print("sector loss rates (resolved):")
for s_ in range(8):
    m = known & (d["sector"] == s_)
    print(f"  sector {s_}: n={m.sum():3d} loss={loss[m].mean():.3f}")
print("region loss rates (resolved):")
for r_ in range(3):
    m = known & (d["region"] == r_)
    print(f"  region {r_}: n={m.sum():3d} loss={loss[m].mean():.3f}")

print()
print("leverage slope by sector group (N05 sample = sectors 1,4,6), year FE:")
cyc = np.isin(d["sector"], [1, 4, 6])
for label, m in [("sectors 1,4,6", cyc), ("other sectors", ~cyc)]:
    mm = known & m
    Xl = np.hstack([year_dummies(year[mm], yrs), f["x_lev"][mm][:, None]])
    b, s, _ = logit_fit(Xl, loss[mm], prior_prec=np.r_[np.full(15, 1e-3), 0.0])
    print(f"  {label}: n={mm.sum()} coef={b[-1]:+.3f} ({s[-1]:.3f})")

print()
lm = np.log(d["multiple"][known].astype(float))
print("log multiple: mean %.3f sd %.3f skew %.3f  quantiles 1/5/25/50/75/95/99: %s" % (
    lm.mean(), lm.std(), float(((lm - lm.mean()) ** 3).mean() / lm.std() ** 3), np.round(np.quantile(lm, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]), 3)))
print("share with multiple<1:", (lm < 0).mean())
