"""Paired comparison of daily net-return series from the evaluator's series files (dev split)."""
import json, sys, numpy as np
L = "../../../ledger/series/%s.json"
ids = {p.split()[0].split("\\")[-1].split("/")[-1]: p.split()[1] for p in open("summary_all.txt")}
def ser(name):
    j = json.load(open(L % ids[name])); k = [k for k in j if k != "unit_ids"]
    return np.array(j[k[0]], float)
sh = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(252)
def sharpe_diff_se(a, b, block=21, n=4000, seed=0):
    rng = np.random.default_rng(seed); T = len(a); nb = T // block; out = []
    for _ in range(n):
        st = rng.integers(0, T - block + 1, nb); idx = (st[:, None] + np.arange(block)).ravel()
        out.append(sh(a[idx]) - sh(b[idx]))
    return np.std(out)
def cmp(x, y):
    a, b = ser(x), ser(y); d = a - b; T = len(d)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(T))
    thirds = [sh(a[i * T // 3:(i + 1) * T // 3]) - sh(b[i * T // 3:(i + 1) * T // 3]) for i in range(3)]
    print("%s minus %s (%s, %s): sharpe_diff=%.4f block_bootstrap_se=%.4f mean_daily_diff_bp=%.4f t_mean_diff=%.2f sharpe_diff_by_third=[%s] corr=%.3f" % (
        x, y, ids[x], ids[y], sh(a) - sh(b), sharpe_diff_se(a, b), d.mean() * 1e4, t, ", ".join("%.3f" % v for v in thirds), np.corrcoef(a, b)[0, 1]))
for r in ("R1", "R2"):
    for a in ("0p5", "0p25", "0p1"): cmp("pa_%s_a%s" % (r, a), "pa_%s_a1p0" % r)
    cmp("ema_%s_a0p2" % r, "pa_%s_a1p0" % r)
    cmp("pa_%s_a0p25" % r, "ema_%s_a0p2" % r)
