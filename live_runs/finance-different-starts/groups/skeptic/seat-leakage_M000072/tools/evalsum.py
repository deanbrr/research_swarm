import sys, json
d = json.load(open(sys.argv[1]))
if "error" in d and d.get("id") is None:
    print("ERROR:", d["error"]); sys.exit(0)
m = d.get("public_metrics") or {}
g = d.get("diagnostics") or {}
print("id=%s cand=%s valid=%s health_ok=%s cached_from=%s" % (d.get("id"), d.get("cand_id"), d.get("valid"), (d.get("health") or {}).get("ok"), d.get("cached_from")))
if not d.get("valid"):
    print("error:", d.get("error")); print(json.dumps(d.get("diagnostics"))[:1500]); sys.exit(0)
print("score=%r se=%.4f" % (d.get("public_score"), d.get("score_se") or float("nan")))
print("gross_sharpe=%.4f turnover=%.5f active_fraction=%.4f gross_exposure=%.4f" % (m.get("gross_sharpe"), m.get("turnover"), m.get("active_fraction"), m.get("gross_exposure")))
print("mean_daily_gross_bp=%.4f cost_bp=%.4f net_bp=%.4f breakeven_bp=%s" % (g.get("mean_daily_gross_bp"), g.get("mean_daily_cost_bp"), g.get("mean_daily_net_bp"), g.get("breakeven_cost_bp")))
print("net_by_cost_multiple=%s" % json.dumps({k: round(v, 4) for k, v in (g.get("net_sharpe_at_cost_multiple") or {}).items()}))
print("net_by_third=%s" % [round(v, 4) for v in (g.get("net_sharpe_by_third") or [])])
print("champion_correlation=%s" % json.dumps(d.get("champion_correlation")))
print("behaviour_twins=%s" % json.dumps(d.get("behaviour_twins"))[:600])
print("health=%s" % json.dumps(d.get("health")))
print("candidate_seconds=%s" % g.get("candidate_seconds"))
