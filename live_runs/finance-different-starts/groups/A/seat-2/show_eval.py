"""Print one line from a saved `swarm eval` reply (values copied, not recomputed)."""
import json
import sys

p, name = sys.argv[1:3]
try:
    d = json.load(open(p))
except Exception:
    print(name, "UNPARSEABLE", open(p).read()[:400])
    sys.exit(0)
if "error" in d and not d.get("id"):
    print(name, "ERROR", str(d)[:400])
    sys.exit(0)
m, g = d.get("public_metrics") or {}, d.get("diagnostics") or {}
print("%s id=%s cand=%s valid=%s health=%s cached_from=%s score=%s se=%s gross=%s turnover=%s active=%s cost_mult=%s "
      "thirds=%s best5=%s twins=%s secs=%s" % (
          name, d.get("id"), d.get("cand_id"), d.get("valid"), (d.get("health") or {}).get("ok"), d.get("cached_from"),
          d.get("public_score"), d.get("score_se"), m.get("gross_sharpe"), m.get("turnover"), m.get("active_fraction"),
          g.get("net_sharpe_at_cost_multiple"), g.get("net_sharpe_by_third"),
          g.get("share_of_net_return_from_best_5_days"), d.get("behaviour_twins"), g.get("candidate_seconds")))
