import json, glob, sys
for p in sorted(glob.glob("evals_r2/*.json")):
    j = json.load(open(p))
    if not j.get("valid"): print(p, "INVALID", j.get("error")); continue
    m = j["public_metrics"]; d = j["diagnostics"]
    print("%s %s net=%.4f gross=%.4f turnover=%.5f gross_exp=%.4f active=%.3f breakeven_bp=%.2f cost_mult=%s thirds=%s health_ok=%s rt=%.0fs" % (
        p.split("/")[-1][:-5], j["id"], j["public_score"], m["gross_sharpe"], m["turnover"], m["gross_exposure"], m["active_fraction"],
        d["breakeven_cost_bp"], [round(v, 3) for v in d["net_sharpe_at_cost_multiple"].values()], [round(v, 3) for v in d["net_sharpe_by_third"]], j["health"]["ok"], j["runtime_s"]))
