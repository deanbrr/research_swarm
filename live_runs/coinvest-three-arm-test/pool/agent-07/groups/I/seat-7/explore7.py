"""Sponsor component in the continuous outcome: residual of log multiple on decision-year effects and the 12
note cues; between-sponsor F statistic, permutation null (sponsor labels permuted). Same for sector as a
comparison. In-sample description of the public table (570 resolved deals), not a score."""
import numpy as np
import replay, importlib.util
table = replay.load_table()
mod = replay.load_candidate("cand_eb.py")
known = table["outcome_period"] >= 0
X = mod._cues({k: v[known] for k, v in table.items()})
yr = table["year"][known]; n = known.sum()
YFE = np.zeros((n, 15)); YFE[np.arange(n), yr] = 1.0
Z = np.column_stack([YFE, X])
def resid(t):
    b, *_ = np.linalg.lstsq(Z, t, rcond=None)
    return t - Z @ b
def fstat(e, lab, min_n=2):
    ids, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= min_n
    e = e[keep]; ids, inv, cnt = np.unique(lab[keep], return_inverse=True, return_counts=True)
    means = np.bincount(inv, weights=e) / cnt
    ssb = np.sum(cnt * (means - e.mean()) ** 2); ssw = np.sum((e - means[inv]) ** 2)
    k = ids.size
    return (ssb / (k - 1)) / (ssw / (e.size - k)), k, e.size
rng = np.random.default_rng(5)
for name, t in (("log multiple", np.log(table["multiple"][known])), ("loss (0/1)", table["loss"][known])):
    e = resid(t)
    for fam in ("sponsor", "sector"):
        lab = table[fam][known]
        f, k, m = fstat(e, lab)
        null = np.array([fstat(e, rng.permutation(lab))[0] for _ in range(2000)])
        print(f"{name:13s} by {fam:8s}: F={f:.3f} over {k} groups, {m} deals ; permutation null mean {null.mean():.3f} p95 {np.quantile(null, .95):.3f} ; F exceeds {int((f > null).sum())} of 2000")
# persistence across halves of the sample: sponsor mean residual in even vs odd decision years
e = resid(np.log(table["multiple"][known])); lab = table["sponsor"][known]
ev = yr % 2 == 0
a, b, w = [], [], []
for s in np.unique(lab):
    m1 = (lab == s) & ev; m2 = (lab == s) & ~ev
    if m1.sum() >= 3 and m2.sum() >= 3:
        a.append(e[m1].mean()); b.append(e[m2].mean()); w.append(min(m1.sum(), m2.sum()))
print("sponsors with >=3 resolved deals in even and in odd years: %d ; correlation of their mean log-multiple residuals between the two halves: %+.3f" % (len(a), np.corrcoef(a, b)[0, 1]))
e2 = resid(table["loss"][known])
a, b = [], []
for s in np.unique(lab):
    m1 = (lab == s) & ev; m2 = (lab == s) & ~ev
    if m1.sum() >= 3 and m2.sum() >= 3:
        a.append(e2[m1].mean()); b.append(e2[m2].mean())
print("same for the loss residual: %+.3f" % np.corrcoef(a, b)[0, 1])
