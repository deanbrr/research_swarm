import json, glob, numpy as np
def ser(p):
    j = json.load(open(p)); 
    if isinstance(j, dict):
        for k in ("unit_scores",):
            if k in j: j = j[k]; break
    return np.array(j, float)
names = ["incumbent", "c_f01", "c_burst_k025", "c_burst_k050", "c_burst_k100", "c_always_k010", "c_burst_k050_rel", "c_burst_k050_lag1"]
E = {n: json.load(open("ev_%s.json" % n)) for n in names}
S = {}
for n in names:
    e = E[n]; d = e["diagnostics"]; m = e["public_metrics"]
    S[n] = ser(e["series_file"])
    print("%s %s cand %s valid %s health_ok %s: net_sharpe %.4f se %.4f gross_sharpe %.4f turnover %.5f active_fraction %.3f gross_bp %.4f cost_bp %.4f net_bp %.4f breakeven_cost_bp %.3f sharpe_2x %.4f sharpe_3x %.4f thirds %s best5_share %.4f" % (
        n, e["id"], e["cand_id"], e["valid"], e["health"]["ok"], e["public_score"], e["score_se"], d["gross_sharpe"], m["turnover"], m["active_fraction"], d["mean_daily_gross_bp"], d["mean_daily_cost_bp"], d["mean_daily_net_bp"], d["breakeven_cost_bp"], d["net_sharpe_at_cost_multiple"]["2"], d["net_sharpe_at_cost_multiple"]["3"], ["%.3f" % x for x in d["net_sharpe_by_third"]], d["share_of_net_return_from_best_5_days"]))
    print("   twins %s" % [(t["cand_id"], t["seat"], round(t["correlation"], 4)) for t in e.get("behaviour_twins", [])])
def paired(a, b, label):
    x = S[a] - S[b]; T = len(x)
    def st(v): return v.mean() * 1e4, v.std(ddof=1) / np.sqrt(len(v)) * 1e4
    m, se = st(x)
    th = ["%.3f +- %.3f" % st(x[i:j]) for i, j in ((0, 500), (500, 1000), (1000, 1500))]
    nz = int((np.abs(x) > 1e-12).sum())
    top5 = np.sort(x)[-5:].sum() / x.sum() if x.sum() != 0 else float("nan")
    print("PAIRED %s: %s minus %s daily net: mean %.4f bp se %.4f bp t %.2f ; thirds (bp, mean +- se) %s ; days differing %d ; share of total gain from best 5 days %.3f ; identical series %s" % (label, a, b, m, se, m / se if se > 0 else float("nan"), th, nz, top5, bool(nz == 0)))
for n in names[2:]: paired(n, "c_f01", "vs f01 base")
for n in ("c_f01", "c_burst_k050", "c_burst_k100"): paired(n, "incumbent", "vs incumbent")
paired("c_burst_k050_rel", "c_burst_k050", "relative vs fixed threshold")
