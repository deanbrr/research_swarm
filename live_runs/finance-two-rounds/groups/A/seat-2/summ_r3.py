"""r2e2 analysis. Evaluator series for paired figures; replica (r2lib) for turnover thirds, integrity and simulations (NOT scores)."""
import json, numpy as np, r2lib
BK = 0.8417732501
names = ["r2_R1_base", "r2_R1_k050", "r2_R1_k050_lag1", "r2_R2_base", "r2_R2_k050", "r3_ewr_base", "r3_ewr_k050", "r3_R1_k050_m20"]
E = {n: json.load(open("ev_%s.json" % n)) for n in names}
def ser(p):
    j = json.load(open(p))
    if isinstance(j, dict): j = j["unit_scores"]
    return np.array(j, float)
S = {n: ser(E[n]["series_file"]) for n in names}
F, R = r2lib.data(); fl, sp = r2lib.flags(F); T = len(R)
TH = ((0, 500), (500, 1000), (1000, 1500))
def st(v): return v.mean() * 1e4, v.std(ddof=1) / np.sqrt(len(v)) * 1e4
def sh(x): return x.mean() / x.std(ddof=1) * np.sqrt(252)
def boot(a, b, seed=0, B=2000, L=21):
    rng = np.random.default_rng(seed); n = len(a); nb = int(np.ceil(n / L)); out = np.zeros(B)
    for i in range(B):
        st0 = rng.integers(0, n - L + 1, nb); idx = (st0[:, None] + np.arange(L)[None, :]).ravel()[:n]
        out[i] = sh(a[idx]) - sh(b[idx])
    return out.std(ddof=1)
print("== Y1 EVALUATOR METRICS (dev). Incumbent (M000017): net 0.2671, turnover 0.423, thirds 0.240/1.129/-0.561")
for n in ("r3_ewr_base", "r3_ewr_k050", "r3_R1_k050_m20", "r2_R1_k050"):
    e = E[n]; d = e["diagnostics"]; m = e["public_metrics"]
    print("%s %s cand %s valid %s health_ok %s cached_from %s: net_sharpe %.4f se %.4f gross_sharpe %.4f turnover %.5f active_fraction %.3f gross_exposure %.3f gross_bp %.4f cost_bp %.4f net_bp %.4f sharpe_2x %.4f thirds %s best5_share %.4f" % (
        n, e["id"], e["cand_id"], e["valid"], e["health"]["ok"], e.get("cached_from"), e["public_score"], e["score_se"], d["gross_sharpe"], m["turnover"], m["active_fraction"], m["gross_exposure"], d["mean_daily_gross_bp"], d["mean_daily_cost_bp"], d["mean_daily_net_bp"], d["net_sharpe_at_cost_multiple"]["2"], "/".join("%.3f" % x for x in d["net_sharpe_by_third"]), d["share_of_net_return_from_best_5_days"]))
print("check: sh() of series r2_R1_k050 = %.6f against evaluator %.6f" % (sh(S["r2_R1_k050"]), E["r2_R1_k050"]["public_score"]))
a, b = "r3_ewr_k050", "r3_ewr_base"; x = S[a] - S[b]; m, se = st(x)
print("PAIRED %s minus %s: mean %.4f bp se %.4f t %.2f ; thirds (bp mean +- se) %s ; days differing %d ; Sharpe added %.4f (block-bootstrap se %.4f)" % (a, b, m, se, m / se, " | ".join("%.3f +- %.3f" % st(x[i:j]) for i, j in TH), int((np.abs(x) > 1e-12).sum()), sh(S[a]) - sh(S[b]), boot(S[a], S[b])))
cnt = 0; parts = []
for s0 in (80, 435, 790, 1145):
    xa = S[a][s0:s0 + 355]; xb = S[b][s0:s0 + 355]; xx = xa - xb; m, se = st(xx); cnt += int(m > se)
    parts.append("start %d: gain %.3f +- %.3f bp/day (t %.2f), Sharpe base %.3f tilt %.3f added %.3f (se %.3f)" % (s0, m, se, m / se, sh(xb), sh(xa), sh(xa) - sh(xb), boot(xa, xb, seed=s0)))
print("WINDOWS %s minus %s: windows with gain above one SE %d of 4" % (a, b, cnt))
for p in parts: print("   " + p)
o = np.argsort(x)[::-1][:5]; ya = S[a].copy(); ya[o] = S[b][o]; m5, se5 = st(ya - S[b])
print("DROP5 %s minus %s: best five days %s supply %.3f of the total gain ; with those days set to the base return: gain %.4f bp/day, se %.4f, t %.2f ; Sharpe added %.4f" % (a, b, sorted(int(i) for i in o), x[o].sum() / x.sum(), m5, se5, m5 / se5, sh(ya) - sh(S[b])))
for n in ("r3_ewr_base", "r3_ewr_k050"):
    net, to, W = r2lib.run(n + ".py", F, R)
    print("TURNOVER %s: replica whole %.5f (evaluator %.5f) ; thirds %s ; max abs difference of replica daily net from evaluator series %.2e" % (n, to.mean(), E[n]["public_metrics"]["turnover"], "/".join("%.4f" % to[i:j].mean() for i, j in TH), np.abs(net - S[n]).max()))
print("== Y2 bounded sign memory (last 20 bursts)")
d = np.abs(S["r3_R1_k050_m20"] - S["r2_R1_k050"])
print("M20 on unmodified dev: r3_R1_k050_m20 %s net_sharpe %.4f ; r2_R1_k050 %s net_sharpe %.4f ; max abs difference of the two evaluator daily series %.2e ; days differing %d" % (E["r3_R1_k050_m20"]["id"], E["r3_R1_k050_m20"]["public_score"], E["r2_R1_k050"]["id"], E["r2_R1_k050"]["public_score"], d.max(), int((d > 1e-12).sum())))
CUT = 750; Ff = F.copy(); Ff[CUT:, :, 5] *= -1.0
nb, _, _ = r2lib.run("r2_R1_base.py", Ff, R)
late = np.where(fl & (np.arange(T) >= CUT))[0]
for c in ("r2_R1_k050.py", "r3_R1_k050_m20.py"):
    nt, _, W = r2lib.run(c, Ff, R); x = nt - nb
    # side traded on each late burst: sign of correlation between the tilt book change and the flipped f05 book
    nbW = r2lib.run("r2_R1_base.py", Ff, R)[2]
    side = np.array([np.sign((W[s] - nbW[s]) @ r2lib.book(Ff[s][:, 5])) for s in late])
    first = int(late[np.argmax(side < 0)]) if (side < 0).any() else None
    nwrong = int((side > 0).sum())
    blocks = " ".join("%+.3f" % (x[i:i + 150].mean() * 1e4) for i in range(CUT, T, 150))
    print("SIM f05 sign flipped from day 750 [%s]: bursts from day 750: %d ; bursts traded with the pre-flip sign %d ; first burst day traded with the new sign: %s ; tilt minus base days 750-1499 %.4f bp/day (se %.4f) ; by 150-day block (bp/day) %s ; Sharpe 750-1499 base %.4f tilt %.4f" % (c, len(late), nwrong, first, st(x[CUT:])[0], st(x[CUT:])[1], blocks, r2lib.sharpe(nb[CUT:]), r2lib.sharpe(nt[CUT:])))
print("== Y3 integrity (replica): cold call against incremental run, and invariance to later data")
rng = np.random.default_rng(1)
days = sorted(set([int(i) for i in np.where(fl)[0][10::4]] + [int(i) for i in rng.integers(50, T, 20)] + [T - 1]))
F2 = F.copy(); R2 = R.copy(); F2[1001:] = rng.normal(size=F2[1001:].shape); R2[1000:] = rng.normal(size=R2[1000:].shape) * 0.01
for c in ("r2_R1_k050.py", "r3_R1_k050_m20.py", "r3_ewr_k050.py"):
    net, to, W = r2lib.run(c, F, R); mx = 0.0
    for t in days:
        m = r2lib.load(c); w = np.asarray(m.positions(F[:t + 1], R[:t]), float); w = w - w.mean(); g = np.abs(w).sum(); w = w / g if g > 1 else w
        mx = max(mx, float(np.abs(w - W[t]).max()))
    net2, to2, W2 = r2lib.run(c, F2, R2)
    print("INTEGRITY %s: cold call (fresh module, one call) against incremental run at %d days (%d of them burst days): max abs weight difference %.2e ; days 0-1000 after replacing every feature row after day 1000 and every return from day 1000 with noise: max abs weight difference %.2e" % (c, len(days), int(fl[days].sum()), mx, float(np.abs(W2[:1001] - W[:1001]).max())))
print("== Y4 calibration of the one-bucket pattern: rolling 355-day dev windows (starts 80, 85, ..., 1145), bucket = round(Sharpe / 0.8417732501), evaluator daily series")
starts = list(range(80, 1146, 5))
for a, b in (("r2_R1_k050", "r2_R1_base"), ("r2_R2_k050", "r2_R2_base"), ("r3_ewr_k050", "r3_ewr_base"), ("r2_R1_k050_lag1", "r2_R1_base")):
    dd = np.array([int(round(sh(S[a][s:s + 355]) / BK)) - int(round(sh(S[b][s:s + 355]) / BK)) for s in starts])
    ds = np.array([sh(S[a][s:s + 355]) - sh(S[b][s:s + 355]) for s in starts])
    print("BUCKETS %s against %s: %d windows ; bucket difference -1: %d, 0: %d, +1: %d, +2 or more: %d ; share at +1 or more %.3f ; Sharpe difference min %.3f median %.3f max %.3f" % (a, b, len(starts), int((dd <= -1).sum()), int((dd == 0).sum()), int((dd == 1).sum()), int((dd >= 2).sum()), float((dd >= 1).mean()), ds.min(), np.median(ds), ds.max()))
