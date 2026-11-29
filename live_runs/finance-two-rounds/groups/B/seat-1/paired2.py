"""Stage r1e2 paired comparisons of evaluator daily net series (dev)."""
import json, numpy as np
L = "../../../ledger/series/%s.json"
ids = {}
for fn in ("summary_all.txt", "summary_s2.txt"):
    for p in open(fn):
        q = p.split(); ids[q[0].replace("\\", "/").split("/")[-1]] = q[1]
def ser(name):
    j = json.load(open(L % ids[name])); k = [k for k in j if k != "unit_ids"]
    return np.array(j[k[0]], float)
sh = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(252)
def se(a, b, block=21, n=4000, seed=0):
    rng = np.random.default_rng(seed); T = len(a); nb = T // block; out = []
    for _ in range(n):
        st = rng.integers(0, T - block + 1, nb); idx = (st[:, None] + np.arange(block)).ravel()
        out.append(sh(a[idx]) - sh(b[idx]))
    return np.std(out)
def cmp(x, y):
    a, b = ser(x), ser(y); T = len(a)
    th = [sh(a[i * T // 3:(i + 1) * T // 3]) - sh(b[i * T // 3:(i + 1) * T // 3]) for i in range(3)]
    print("%s minus %s (%s, %s): sharpe_diff=%.4f block_bootstrap_se=%.4f sharpe_diff_by_third=[%s] corr=%.3f" % (
        x, y, ids[x], ids[y], sh(a) - sh(b), se(a, b), ", ".join("%.3f" % v for v in th), np.corrcoef(a, b)[0, 1]))
for r in ("R1", "R2"):
    cmp("s2_pa_z2_%s" % r, "pa_%s_a0p25" % r)
    cmp("s2_pa_z2_%s" % r, "pa_%s_a1p0" % r)
    cmp("s2_band_%s" % r, "pa_%s_a0p25" % r)
    cmp("s2_band_%s" % r, "pa_%s_a1p0" % r)
