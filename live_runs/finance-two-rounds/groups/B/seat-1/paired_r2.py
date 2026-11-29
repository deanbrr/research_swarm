"""Round 2: dev 2x2 (f01, R2) x (daily, a=0.25) from evaluator series; full dev and four 355-day windows, bucketed at the selection step."""
import json, numpy as np
STEP = 0.8417732500909205
L = "../../../ledger/series/%s.json"
ids = {"f01_daily": "E000104", "f01_a025": "E000102", "R2_daily": "E000103", "R2_a025": "E000035", "incumbent_copy": "E000041"}
def ser(e):
    j = json.load(open(L % e)); k = [k for k in j if k != "unit_ids"]
    return np.array(j[k[0]], float)
S = {n: ser(e) for n, e in ids.items()}
sh = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(252)
bk = lambda v: int(np.round(v / STEP))
def bse(a, b, block=21, n=4000, seed=0):
    rng = np.random.default_rng(seed); T = len(a); nb = T // block; out = []
    for _ in range(n):
        st = rng.integers(0, T - block + 1, nb); idx = (st[:, None] + np.arange(block)).ravel()
        out.append(sh(a[idx]) - sh(b[idx]))
    return np.std(out)
cells = ["f01_daily", "f01_a025", "R2_daily", "R2_a025"]
pairs = [("f01_a025", "f01_daily", "trade-rate axis at f01"), ("R2_a025", "R2_daily", "trade-rate axis at R2"),
         ("R2_daily", "f01_daily", "forecast axis at daily"), ("R2_a025", "f01_a025", "forecast axis at a=0.25"),
         ("R2_a025", "f01_daily", "diagonal: the two cells measured on selection in round 1")]
print("bucket step %.10f ; bucket index = round(sharpe / step)" % STEP)
print("== full dev (1500 days) ==")
for c in cells + ["incumbent_copy"]: print("cell %s (%s): sharpe=%.4f" % (c, ids[c], sh(S[c])))
for x, y, lab in pairs:
    a, b = S[x], S[y]; d = a - b
    print("full dev %s minus %s [%s]: sharpe_diff=%.4f block_bootstrap_se=%.4f mean_daily_diff_bp=%.4f t_mean_diff=%.2f corr=%.3f" % (
        x, y, lab, sh(a) - sh(b), bse(a, b), d.mean() * 1e4, d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), np.corrcoef(a, b)[0, 1]))
W = [80, 435, 790, 1145]
print("== four 355-day dev windows starting at days 80, 435, 790, 1145 ==")
for c in cells + ["incumbent_copy"]:
    v = [sh(S[c][w:w + 355]) for w in W]
    print("window cell %s: sharpe=[%s] buckets=%s bucket_range=%d" % (c, ", ".join("%.3f" % x for x in v), [bk(x) for x in v], max(map(bk, v)) - min(map(bk, v))))
for x, y, lab in pairs + [(c, "incumbent_copy", "cell minus incumbent") for c in cells]:
    v = [sh(S[x][w:w + 355]) - sh(S[y][w:w + 355]) for w in W]
    bd = [bk(sh(S[x][w:w + 355])) - bk(sh(S[y][w:w + 355])) for w in W]
    se = [bse(S[x][w:w + 355], S[y][w:w + 355], n=2000) for w in W]
    print("window diff %s minus %s [%s]: sharpe_diff=[%s] se355=[%s] bucket_diff=%s" % (x, y, lab, ", ".join("%.3f" % q for q in v), ", ".join("%.3f" % q for q in se), bd))
print("== ordering test per window (same rule as red-team b) ==")
for w in W:
    b = {c: bk(sh(S[c][w:w + 355])) for c in cells}
    tr = min(b["f01_a025"], b["R2_a025"]) > max(b["f01_daily"], b["R2_daily"])
    fc = min(b["R2_daily"], b["R2_a025"]) > max(b["f01_daily"], b["f01_a025"])
    tr2 = (b["f01_a025"] - b["f01_daily"] >= 2) and (b["R2_a025"] - b["R2_daily"] >= 2)
    print("window %d: buckets %s ; both a=0.25 cells strictly above both daily cells: %s ; both trade-rate steps >= 2 buckets: %s ; both R2 cells strictly above both f01 cells: %s" % (w, b, tr, tr2, fc))
