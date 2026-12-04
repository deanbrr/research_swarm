"""N06 (add_ons): is there a decision-time route to it? A sponsor's earlier add-on record (known outcomes only)
against the current deal's outcome, after the model signals. Public table only."""
import numpy as np
from scipy import stats
import importlib.util

spec = importlib.util.spec_from_file_location("c1", "c1.py")
c1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c1)
P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
known = ~np.isnan(d["loss"])
n = int(known.sum())
y = np.log(d["multiple"][known])
F = c1._features(d)[known]
yr = d["year"][known]
sec = d["sector"][known]
sp = d["sponsor"][known]
per = d["period"][known]
ao = d["add_ons"][known]
Yd = np.column_stack([(yr == k).astype(float) for k in range(15)])
Sd = np.column_stack([(sec == k).astype(float) for k in range(1, 8)])
X = np.column_stack([Yd, Sd, F])
b, *_ = np.linalg.lstsq(X, y, rcond=None)
res = y - X @ b
print("add_ons vs log multiple (same deal): corr = %.3f" % np.corrcoef(ao, y)[0, 1])
# add_ons explained by sponsor? one-way anova
u, c = np.unique(sp, return_counts=True)
gm = np.array([ao[sp == s].mean() for s in u])
ssb = (c * (gm - ao.mean()) ** 2).sum()
ssw = sum(((ao[sp == s] - ao[sp == s].mean()) ** 2).sum() for s in u)
k = len(u)
Fv = (ssb / (k - 1)) / (ssw / (n - k))
print("add_ons by sponsor: F=%.2f p=%.4f" % (Fv, 1 - stats.f.cdf(Fv, k - 1, n - k)))
# add_ons after removing its link with the deal's own multiple
A = np.column_stack([np.ones(n), y])
ab, *_ = np.linalg.lstsq(A, ao, rcond=None)
aor = ao - A @ ab
gm = np.array([aor[sp == s].mean() for s in u])
ssb = (c * (gm - aor.mean()) ** 2).sum()
ssw = sum(((aor[sp == s] - aor[sp == s].mean()) ** 2).sum() for s in u)
Fv = (ssb / (k - 1)) / (ssw / (n - k))
print("add_ons net of own log multiple, by sponsor: F=%.2f p=%.4f" % (Fv, 1 - stats.f.cdf(Fv, k - 1, n - k)))
# decision-time proxy: mean add_ons of the sponsor's deals whose outcome was known at the decision
pm = np.full(n, np.nan)
pn = np.zeros(n)
for i in range(n):
    r = (sp == sp[i]) & (per + 20 <= per[i])
    if r.any():
        pm[i] = ao[r].mean()
        pn[i] = r.sum()
for mn in (1, 3):
    ok = pn >= mn
    cr = np.corrcoef(pm[ok], res[ok])[0, 1]
    cl = np.corrcoef(pm[ok], d["loss"][known][ok])[0, 1]
    ca = np.corrcoef(pm[ok], ao[ok])[0, 1]
    print(f"sponsor's earlier mean add_ons (>= {mn} known): n={ok.sum()} corr with own add_ons {ca:+.3f}, with loss {cl:+.3f}, with model residual of log multiple {cr:+.3f} (se about {1/np.sqrt(ok.sum()):.3f})")
# add_ons predictable from decision-time signals?
Xa = np.column_stack([np.ones(n), Sd, F])
ba, *_ = np.linalg.lstsq(Xa, ao, rcond=None)
ra = ao - Xa @ ba
print("add_ons regressed on decision-time signals + sector: R2 = %.3f" % (1 - ra.var() / ao.var()))
ba2, *_ = np.linalg.lstsq(np.column_stack([Xa, y]), ao, rcond=None)
ra2 = ao - np.column_stack([Xa, y]) @ ba2
print("  adding the deal's own log multiple: R2 = %.3f" % (1 - ra2.var() / ao.var()))
