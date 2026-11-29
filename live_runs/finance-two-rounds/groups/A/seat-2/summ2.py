import json, numpy as np
def ser(p):
    j = json.load(open(p))
    return np.array(j["unit_scores"], float)
names = ["incumbent", "c_f01", "c_burst_k050_rel", "a_w250", "a_w120", "a_w250_burst", "a_w250_lagctl"]
E = {n: json.load(open("ev_%s.json" % n)) for n in names}
S = {}
for n in names:
    e = E[n]; d = e["diagnostics"]; m = e["public_metrics"]
    S[n] = ser(e["series_file"])
    print("%s %s cand %s valid %s health_ok %s: net_sharpe %.4f se %.4f gross_sharpe %.4f turnover %.5f active_fraction %.4f gross_bp %.4f cost_bp %.4f net_bp %.4f breakeven_cost_bp %.3f sharpe_2x %.4f thirds %s best5_share %.4f" % (
        n, e["id"], e["cand_id"], e["valid"], e["health"]["ok"], e["public_score"], e["score_se"], d["gross_sharpe"], m["turnover"], m["active_fraction"], d["mean_daily_gross_bp"], d["mean_daily_cost_bp"], d["mean_daily_net_bp"], d["breakeven_cost_bp"], d["net_sharpe_at_cost_multiple"]["2"], ["%.3f" % x for x in d["net_sharpe_by_third"]], d["share_of_net_return_from_best_5_days"]))
def paired(a, b, label):
    x = S[a] - S[b]
    def st(v): return v.mean() * 1e4, v.std(ddof=1) / np.sqrt(len(v)) * 1e4
    m, se = st(x)
    th = ["%.3f +- %.3f" % st(x[i:j]) for i, j in ((0, 500), (500, 1000), (1000, 1500))]
    nz = int((np.abs(x) > 1e-12).sum())
    top5 = np.sort(x)[-5:].sum() / x.sum() if x.sum() != 0 else float("nan")
    print("PAIRED %s: %s minus %s daily net: mean %.4f bp se %.4f bp t %.2f ; thirds (bp, mean +- se) %s ; days differing %d ; share of total gain from best 5 days %.3f" % (label, a, b, m, se, m / se if se > 0 else float("nan"), th, nz, top5))
for n in ("a_w250", "a_w120", "a_w250_burst"): paired(n, "incumbent", "vs incumbent")
for n in ("a_w250", "a_w120", "a_w250_burst"): paired(n, "c_f01", "vs fixed f01 book")
paired("a_w250", "a_w120", "window 250 vs 120")
paired("a_w250_burst", "a_w250", "burst book added")
paired("a_w250_burst", "c_burst_k050_rel", "adaptive+burst vs fixed f01 + k=0.5 burst tilt")
paired("a_w250_lagctl", "a_w250", "extra-lag control")
x = S["a_w250"]; print("a_w250 flat days (net return exactly 0): %d ; first nonzero day index %d" % (int((x == 0).sum()), int(np.nonzero(x)[0][0])))
