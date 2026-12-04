"""Log-multiple regression as the sharper instrument: which extra cues survive beside the core,
does the latent-outcome reading hold inside winners and inside losers, leverage by sector group."""
import numpy as np
from feat import load, features, year_dummies

d = load()
f = features(d)
loss = d["loss"].astype(float)
known = ~np.isnan(loss)
year = d["year"]
yrs = np.arange(15)
m = known
YD = year_dummies(year[m], yrs)
lm = np.log(d["multiple"][m].astype(float))
core = ["f_noreq", "x_resp", "f_first", "x_quart", "x_synd", "x_lev", "x_prem", "x_gp"]
cyc = np.isin(d["sector"], [1, 4, 6]).astype(float)
f["x_lev_cyc"] = f["x_lev"] * cyc
f["x_lev_non"] = f["x_lev"] * (1 - cyc)
f["cyc"] = cyc


def ols(cols, rows=None, yd=True, extra=None):
    rows = np.ones(m.sum(), bool) if rows is None else rows
    X = np.stack([f[c][m][rows] for c in cols], axis=1)
    if extra is not None:
        X = np.hstack([X, extra[rows]])
    base = YD[rows] if yd else np.ones((rows.sum(), 1))
    keep = base.sum(axis=0) > 0
    base = base[:, keep]
    XX = np.hstack([base, X])
    yy = lm[rows]
    beta, *_ = np.linalg.lstsq(XX, yy, rcond=None)
    res = yy - XX @ beta
    dof = len(yy) - XX.shape[1]
    s2 = (res ** 2).sum() / dof
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(XX.T @ XX)))
    k0 = base.shape[1]
    return beta[k0:], se[k0:], (res ** 2).sum(), dof


print("A. extra cue added to core 8 (OLS on log multiple, year dummies): coef (se) t")
b, s, rss0, dof0 = ols(core)
print("   core: " + "  ".join(f"{c} {b[j]:+.3f} ({s[j]:.3f})" for j, c in enumerate(core)))
extras = ["x_dtd", "x_d2f", "x_d2f_lin", "x_roll", "f_roll", "x_growth", "f_growth", "x_margin", "f_margin", "x_conc", "f_conc", "x_tenure", "f_tenure", "U",
          "x_fee", "x_auct", "x_adv", "x_room", "x_deck", "x_site", "x_board", "x_age", "x_emp", "x_smed", "reg1", "reg2"]
for c in extras:
    b, s, rss, dof = ols(core + [c])
    print(f"   + {c:9s}: {b[-1]:+.3f} ({s[-1]:.3f}) t={b[-1]/s[-1]:+.2f}")
SEC = np.stack([f[f"sec{s_}"][m] for s_ in range(1, 8)], axis=1)
b, s, rss1, dof1 = ols(core, extra=SEC)
F = ((rss0 - rss1) / 7) / (rss1 / dof1)
print(f"   + 7 sector dummies: F = {F:.2f} on (7, {dof1}); coefs vs software: " + " ".join(f"{b[len(core)+j]:+.2f}" for j in range(7)))
b, s, rss2, dof2 = ols(["f_noreq", "x_resp", "f_first", "x_quart", "x_synd", "x_lev_cyc", "x_lev_non", "x_prem", "x_gp", "cyc"])
print(f"   leverage by sector group: sectors 1,4,6 {b[5]:+.3f} ({s[5]:.3f}); other sectors {b[6]:+.3f} ({s[6]:.3f}); group main effect {b[9]:+.3f} ({s[9]:.3f}); F for the split = {((rss0-rss2)/2)/(rss2/dof2):.2f} on (2, {dof2})")
print("   leverage slope per sector (OLS log multiple with year dummies and the other 7 core cues, one slope per sector):")
for s_ in range(8):
    f[f"lev_s{s_}"] = f["x_lev"] * (d["sector"] == s_)
b, s, _, _ = ols(["f_noreq", "x_resp", "f_first", "x_quart", "x_synd", "x_prem", "x_gp"] + [f"lev_s{s_}" for s_ in range(8)], extra=SEC)
print("     " + "  ".join(f"s{s_} {b[7+s_]:+.3f} ({s[7+s_]:.3f})" for s_ in range(8)))

print()
print("B. latent-outcome reading: core slopes inside winners and inside losers (OLS log multiple, no year dummies)")
y = loss[m]
for label, rows in [("losers  (multiple < 1)", y == 1), ("winners (multiple >= 1)", y == 0)]:
    b, s, _, _ = ols(core, rows=rows, yd=False)
    print(f"   {label} n={rows.sum():3d}: " + "  ".join(f"{c} {b[j]:+.3f} ({s[j]:.3f})" for j, c in enumerate(core)))

print()
print("C. first-fund flag and prior quartile in log multiple: mean log multiple by quartile and for first funds")
q = d["sponsor_prior_quartile"].astype(float)
for qv in [1, 2, 3, 4]:
    k = m & (q == qv)
    print(f"   quartile {qv}: n={k.sum():3d} loss={loss[k].mean():.3f} mean log multiple={np.log(d['multiple'][k]).mean():+.3f}")
k = m & np.isnan(q)
print(f"   first fund: n={k.sum():3d} loss={loss[k].mean():.3f} mean log multiple={np.log(d['multiple'][k]).mean():+.3f}")
print("   syndicate breadth: loss rate and mean log multiple")
sb = d["syndicate_breadth"]
for lo, hi in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 9), (10, 30)]:
    k = m & (sb >= lo) & (sb <= hi)
    print(f"   breadth {lo}-{hi}: n={k.sum():3d} loss={loss[k].mean():.3f} mean log multiple={np.log(d['multiple'][k]).mean():+.3f}")
gp = d["gp_commitment"]
for lo, hi in [(0, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 20)]:
    k = m & (gp >= lo) & (gp < hi)
    print(f"   gp commitment [{lo},{hi}): n={k.sum():3d} loss={loss[k].mean():.3f} mean log multiple={np.log(d['multiple'][k]).mean():+.3f}")
pr = d["entry_multiple"] / d["sector_median_multiple"]
for lo, hi in [(0, 0.8), (0.8, 0.95), (0.95, 1.05), (1.05, 1.2), (1.2, 9)]:
    k = m & (pr >= lo) & (pr < hi)
    print(f"   entry/sector median [{lo},{hi}): n={k.sum():3d} loss={loss[k].mean():.3f} mean log multiple={np.log(d['multiple'][k]).mean():+.3f}")
