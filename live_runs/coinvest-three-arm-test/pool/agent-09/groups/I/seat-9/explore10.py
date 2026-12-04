"""Sponsor structure: does the quartile change within a sponsor, and do a sponsor's earlier known outcomes
or its quartile history predict beyond the current quartile?"""
import numpy as np
from explore6 import d, known, XS, y, mult, yr, N, NAMES, M_TRUST, S_TRUST
from ordfit import fit_ordinal

sp, q, per = d["sponsor"], d["sponsor_prior_quartile"], d["period"]
u, cnt = np.unique(sp, return_counts=True)
print("sponsors", len(u), " deals per sponsor: quantiles", np.quantile(cnt, [0, .25, .5, .75, .9, 1]))
print("\nquartile sequence over time for the eight most frequent sponsors (n = no previous fund)")
for s in u[np.argsort(-cnt)][:8]:
    m = sp == s
    seq = "".join("n" if np.isnan(v) else str(int(v)) for v in q[m])
    print(f"sponsor {s:3d} n={m.sum():2d} years {d['year'][m].min()}-{d['year'][m].max()}  {seq}")
nchg = 0; nmulti = 0; first_then_q = 0
runs = []
for s in u:
    m = sp == s
    v = q[m]
    if m.sum() > 1:
        nmulti += 1
        vv = np.where(np.isnan(v), 0, v)
        ch = np.sum(vv[1:] != vv[:-1])
        nchg += ch > 0
        first_then_q += bool(np.isnan(v[0]) and np.any(~np.isnan(v)))
        # length of runs of constant quartile in periods
        st = 0
        pp = per[m]
        for i in range(1, len(vv) + 1):
            if i == len(vv) or vv[i] != vv[st]:
                runs.append(pp[i - 1] - pp[st]); st = i
print(f"sponsors with >1 deal: {nmulti}; with a change of quartile: {nchg}; starting without a previous fund and getting a quartile later: {first_then_q}")
print("span in quarters of runs of constant quartile: quantiles", np.quantile(runs, [.25, .5, .75, .9, 1]))
print("first deal period of each sponsor: quantiles", np.quantile([per[sp == s].min() for s in u], [0, .25, .5, .75, 1]))
print("last deal period of each sponsor: quantiles", np.quantile([per[sp == s].max() for s in u], [0, .25, .5, .75, 1]))

# features known at decision time
X10 = XS[:, :10]; M10, S10 = M_TRUST[:10], S_TRUST[:10]; iq = NAMES.index("quart_lin")
C7 = (0.6, 0.8, 1.0, 1.25, 1.6, 2.1, 3.0); W = [1.0 if c > 1.0 else 0.0 for c in C7]
base = fit_ordinal(X10, mult, C7, W, [iq], M10, S10, return_all=True)
a, b = base[0], base[1]
eta_all = np.full(len(sp), np.nan); eta_all[known] = X10 @ b
kidx = np.where(known)[0]
lm = np.log(d["multiple"])
res_loss = np.full(len(sp), np.nan); res_loss[known] = y - 1 / (1 + np.exp(-(a[2] + X10 @ b)))
past_n = np.zeros(N); past_res = np.zeros(N); past_lm = np.zeros(N); mean_q = np.zeros(N); n_deals_before = np.zeros(N); n_recent = np.zeros(N)
glm = np.nanmean(lm[known])
for j, i in enumerate(kidx):
    same = sp == sp[i]
    prev = same & (per < per[i])
    done = prev & known & (per <= per[i] - 20)
    past_n[j] = done.sum()
    past_res[j] = np.nansum(res_loss[done]) / (done.sum() + 4.0)
    past_lm[j] = np.nansum(lm[done] - glm) / (done.sum() + 4.0)
    qq = q[prev & ~np.isnan(q)]
    cur = q[i]
    mean_q[j] = (np.mean(qq) - cur) if (len(qq) and not np.isnan(cur)) else 0.0
    n_deals_before[j] = np.log1p(prev.sum())
    n_recent[j] = np.log1p((prev & (per >= per[i] - 8)).sum())
print(f"\nknown deals with at least one earlier known outcome of the same sponsor: {(past_n > 0).sum()} of {N}")
f0 = base[3].fun
for name, v in [("shrunk past loss residual of sponsor", past_res), ("shrunk past log-multiple of sponsor", past_lm),
                ("mean earlier quartile minus current", mean_q), ("log(1+deals of sponsor so far)", n_deals_before),
                ("log(1+deals of sponsor in last 2 years)", n_recent)]:
    z = (v - v.mean()) / (v.std() + 1e-12)
    alt = fit_ordinal(np.column_stack([X10, z]), mult, C7, W, [iq], np.r_[M10, 0.0], np.r_[S10, 10.0], return_all=True)
    print(f"{name:42s} slope per sd {alt[1][10]:+.3f}  deviance drop {2 * (f0 - alt[3].fun):5.2f}")
