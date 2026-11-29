import json, numpy as np, r2lib
names = ["r2_R1_base", "r2_R1_k025", "r2_R1_k050", "r2_R1_k100", "r2_R2_base", "r2_R2_k025", "r2_R2_k050", "r2_R2_k100", "r2_R1_k050_lag1"]
E = {n: json.load(open("ev_%s.json" % n)) for n in names}
def ser(p):
    j = json.load(open(p))
    if isinstance(j, dict): j = j["unit_scores"]
    return np.array(j, float)
S = {n: ser(E[n]["series_file"]) for n in names}
F, R = r2lib.data(); fl, sp = r2lib.flags(F)
TH = ((0, 500), (500, 1000), (1000, 1500))
print("== EVALUATOR METRICS (dev). Incumbent for comparison (M000017): net 0.2671, turnover 0.423, thirds 0.240/1.129/-0.561")
for n in names:
    e = E[n]; d = e["diagnostics"]; m = e["public_metrics"]
    print("%s %s cand %s valid %s health_ok %s: net_sharpe %.4f se %.4f gross_sharpe %.4f turnover %.5f active_fraction %.3f gross_exposure %.3f gross_bp %.4f cost_bp %.4f net_bp %.4f sharpe_2x %.4f thirds %s best5_share %.4f" % (
        n, e["id"], e["cand_id"], e["valid"], e["health"]["ok"], e["public_score"], e["score_se"], d["gross_sharpe"], m["turnover"], m["active_fraction"], m["gross_exposure"], d["mean_daily_gross_bp"], d["mean_daily_cost_bp"], d["mean_daily_net_bp"], d["net_sharpe_at_cost_multiple"]["2"], "/".join("%.3f" % x for x in d["net_sharpe_by_third"]), d["share_of_net_return_from_best_5_days"]))
def st(v): return v.mean() * 1e4, v.std(ddof=1) / np.sqrt(len(v)) * 1e4
def sh(x): return x.mean() / x.std(ddof=1) * np.sqrt(252)
def boot(a, b, seed=0, B=2000, L=21):
    rng = np.random.default_rng(seed); n = len(a); nb = int(np.ceil(n / L)); out = np.zeros(B)
    for i in range(B):
        st0 = rng.integers(0, n - L + 1, nb); idx = (st0[:, None] + np.arange(L)[None, :]).ravel()[:n]
        out[i] = sh(a[idx]) - sh(b[idx])
    return out.std(ddof=1)
print("== PAIRED tilt minus base, evaluator daily net series")
for ref in ("R1", "R2"):
    b = "r2_%s_base" % ref
    for k in ("k025", "k050", "k100"):
        a = "r2_%s_%s" % (ref, k); x = S[a] - S[b]; m, se = st(x)
        print("PAIRED %s minus %s: mean %.4f bp se %.4f t %.2f ; thirds (bp mean +- se) %s ; days differing %d ; Sharpe added %.4f (block-bootstrap se %.4f)" % (a, b, m, se, m / se, " | ".join("%.3f +- %.3f" % st(x[i:j]) for i, j in TH), int((np.abs(x) > 1e-12).sum()), sh(S[a]) - sh(S[b]), boot(S[a], S[b])))
print("== RED TEAM (a) slice power: four 355-day windows, tilt minus base")
for ref in ("R1", "R2"):
    b = "r2_%s_base" % ref
    for k in ("k025", "k050", "k100"):
        a = "r2_%s_%s" % (ref, k); cnt = 0; parts = []
        for s0 in (80, 435, 790, 1145):
            xa = S[a][s0:s0 + 355]; xb = S[b][s0:s0 + 355]; x = xa - xb; m, se = st(x); d = sh(xa) - sh(xb); dse = boot(xa, xb, seed=s0)
            cnt += int(m > se)
            parts.append("start %d: days differing %d, gain %.3f +- %.3f bp/day (t %.2f), Sharpe base %.3f tilt %.3f added %.3f (se %.3f)" % (s0, int((np.abs(x) > 1e-12).sum()), m, se, m / se, sh(xb), sh(xa), d, dse))
        print("WINDOWS %s minus %s: windows with gain above one SE %d of 4" % (a, b, cnt))
        for p in parts: print("   " + p)
print("== RED TEAM (b) lag control")
x = S["r2_R1_k050_lag1"] - S["r2_R1_base"]; m, se = st(x)
print("LAG r2_R1_k050_lag1 minus r2_R1_base: mean %.4f bp se %.4f t %.2f ; thirds %s ; net_sharpe %.4f against base %.4f and same-day tilt %.4f" % (m, se, m / se, " | ".join("%.3f +- %.3f" % st(x[i:j]) for i, j in TH), E["r2_R1_k050_lag1"]["public_score"], E["r2_R1_base"]["public_score"], E["r2_R1_k050"]["public_score"]))
print("== RED TEAM (d) drop the five best days of the paired series")
for a, b in (("r2_R1_k025", "r2_R1_base"), ("r2_R1_k050", "r2_R1_base"), ("r2_R1_k100", "r2_R1_base"), ("r2_R2_k050", "r2_R2_base")):
    x = S[a] - S[b]; o = np.argsort(x)[::-1][:5]; keep = np.ones(len(x), bool); keep[o] = False
    m0, se0 = st(x); m, se = st(x[keep])
    ya = S[a].copy(); ya[o] = S[b][o]
    print("DROP5 %s minus %s: best five days %s supply %.3f of the total gain ; with those five days set to the base return: gain %.4f bp/day (was %.4f), se %.4f, t %.2f ; Sharpe added %.4f (was %.4f)" % (a, b, sorted(int(i) for i in o), x[o].sum() / x.sum(), (ya - S[b]).mean() * 1e4, m0, st(ya - S[b])[1], (ya - S[b]).mean() * 1e4 / st(ya - S[b])[1], sh(ya) - sh(S[b]), sh(S[a]) - sh(S[b])))
print("== TURNOVER BY THIRD (own replica of the evaluator bookkeeping, not a score; whole-sample value checked against the evaluator)")
for n in ("r2_R1_base", "r2_R1_k025", "r2_R1_k050", "r2_R1_k100", "r2_R2_k050", "r2_R2_k100"):
    net, to, W = r2lib.run(n + ".py", F, R)
    print("TURNOVER %s: replica whole %.5f (evaluator %.5f) ; thirds %s ; max abs difference of replica daily net from evaluator series %.2e" % (n, to.mean(), E[n]["public_metrics"]["turnover"], "/".join("%.4f" % to[i:j].mean() for i, j in TH), np.abs(net - S[n]).max()))
