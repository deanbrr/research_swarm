"""A second recorded trait (multi-trait evaluation): `add_ons` is recorded with the outcome. Does a sponsor's
add-on record on its RESOLVED EARLIER deals say anything about the liability of its next deal?
Checked on the 570 resolved public deals (in-sample, rank scale, v1 fixed part)."""
import numpy as np
from scipy import stats
from explore1 import feats, d, known

f = feats(d)
n = int(known.sum())
idx = np.flatnonzero(known)
lm = np.log(d["multiple"][known])
ns = stats.norm.ppf((stats.rankdata(lm) - 0.5) / n)
ao = d["add_ons"][known]
loss = d["loss"][known]
sp = d["sponsor"][known]
per = d["period"][known]
sec = d["sector"][known]
seg = np.isin(sec, [1, 4, 6]).astype(float)
NOTED = ["rd_log2", "rd_miss", "syn_log2", "q_c", "q_miss", "prem", "roll", "dtd_halv", "dfr_band", "gp_log2", "roll_miss"]
cols = [f[k][known] for k in NOTED] + [f["lev"][known] * seg, f["lev"][known] * (1 - seg)]
Zsec = (sec[:, None] == np.arange(8)[None, :]).astype(float)
X = np.column_stack(cols + [Zsec])


def tstat(x, yv=ns, base=X):
    Xe = np.column_stack([base, x])
    be = np.linalg.lstsq(Xe, yv, rcond=None)[0]
    r = yv - Xe @ be
    cov = np.linalg.pinv(Xe.T @ Xe) * (r @ r / (len(yv) - Xe.shape[1]))
    return be[-1], be[-1] / np.sqrt(cov[-1, -1])


print("1. add_ons: distribution", np.bincount(ao.astype(int)), " mean %.3f var %.3f" % (ao.mean(), ao.var()))
print("   loss rate by add_ons: " + " ".join(f"{k}:{loss[ao == k].mean():.3f}(n={np.sum(ao == k)})" for k in range(7) if np.sum(ao == k) > 4))
c, t = tstat(ao)
print(f"   same-deal association (not usable at decision time): liability coefficient per add-on {c:+.3f} (t {t:+.2f})")

print("\n2. is add_ons predictable from decision-time cues? (OLS of add_ons on the v1 fixed part + un-noted cues)")
UN = ["fee", "auct", "adv", "ldroom", "deck", "visits", "board", "growth", "margin", "conc", "tenure", "lage", "lemp", "lentry", "dfr_low"]
Xa = np.column_stack([X] + [f[k][known] for k in UN])
ba = np.linalg.lstsq(Xa, ao, rcond=None)[0]
ra = ao - Xa @ ba
cov = np.linalg.pinv(Xa.T @ Xa) * (ra @ ra / (n - Xa.shape[1]))
names = NOTED + ["lev_seg", "lev_out"] + [f"sec{k}" for k in range(8)] + UN
tv = ba / np.sqrt(np.diag(cov))
print(f"   R2 {1 - ra.var() / ao.var():.4f}; cues with |t|>2: " + " ".join(f"{k}:{v:+.2f}" for k, v in zip(names, tv) if abs(v) > 2 and not k.startswith("sec")))
print("   sector means of add_ons: " + " ".join(f"{k}:{ao[sec == k].mean():.2f}" for k in range(8)))

print("\n3. sponsor repeatability of add_ons and of the liability residual (one-way variance components)")
b0 = np.linalg.lstsq(X, ns, rcond=None)[0]
res = ns - X @ b0
for nm, v in [("add_ons", ao - ao.mean()), ("add_ons net of cues", ra), ("liability residual", res)]:
    us, cnt = np.unique(sp, return_counts=True)
    means = np.array([v[sp == u].mean() for u in us])
    ssb = np.sum(cnt * (means - v.mean()) ** 2); ssw = np.sum((v - means[np.searchsorted(us, sp)]) ** 2)
    k = len(us); msb = ssb / (k - 1); msw = ssw / (n - k)
    n0 = (n - np.sum(cnt ** 2) / n) / (k - 1)
    vb = (msb - msw) / n0
    F = msb / msw
    print(f"   {nm:22s} between-sponsor variance {vb:+.4f}, within {msw:.4f}, intraclass corr {vb / (vb + msw):+.4f}, F {F:.3f} p {stats.f.sf(F, k - 1, n - k):.4f}")

print("\n4. walk-forward-valid sponsor cues: the sponsor's record on deals RESOLVED before this deal's decision quarter")
prev_n = np.zeros(n); prev_ao = np.zeros(n); prev_res = np.zeros(n); prev_loss = np.zeros(n); prev_lm = np.zeros(n)
for i in range(n):
    m = (sp == sp[i]) & (per + 20 <= per[i])
    prev_n[i] = m.sum()
    if m.any():
        prev_ao[i] = ao[m].mean(); prev_res[i] = res[m].mean(); prev_loss[i] = loss[m].mean(); prev_lm[i] = ns[m].mean()
has = prev_n > 0
print(f"   deals whose sponsor has at least one resolved earlier deal: {has.sum()} of {n}; median count among them {np.median(prev_n[has]):.0f}")
gm_ao = ao.mean()
for lam in [1.0, 3.0, 10.0]:
    w = prev_n / (prev_n + lam)
    x = w * (prev_ao - gm_ao)
    c, t = tstat(x)
    print(f"   shrunk sponsor mean add_ons (lambda {lam:4.1f}): coef {c:+.3f} t {t:+.2f}")
    x = w * prev_res
    c, t = tstat(x)
    print(f"   shrunk sponsor mean liability residual (lambda {lam:4.1f}): coef {c:+.3f} t {t:+.2f}")
    x = w * (prev_loss - loss.mean())
    c, t = tstat(x)
    print(f"   shrunk sponsor loss rate (lambda {lam:4.1f}): coef {c:+.3f} t {t:+.2f}")
c, t = tstat(np.log1p(prev_n))
print(f"   log(1 + sponsor's resolved earlier deals): coef {c:+.3f} t {t:+.2f}")
# does the sponsor's earlier add-on mean predict this deal's add_ons at all?
w = prev_n / (prev_n + 3.0)
c, t = tstat(w * (prev_ao - gm_ao), yv=ao, base=np.column_stack([np.ones(n), Zsec[:, 1:]]))
print(f"   this deal's add_ons on shrunk sponsor earlier mean add_ons: coef {c:+.3f} t {t:+.2f}")
