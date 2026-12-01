"""Seat B.2, stage r1e2: one line per saved SW eval reply in r1e2/evals/. Prints evaluator numbers only, as returned.
Usage: python -I r1e2/compact_eval.py [name ...]   (no names: every reply in r1e2/evals/)
"""
import glob
import json
import os
import sys

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
names = sys.argv[1:] or sorted(os.path.basename(p)[:-5] for p in glob.glob(SEAT + "/r1e2/evals/*.json"))
lines = []
for nm in names:
    with open(SEAT + "/r1e2/evals/%s.json" % nm, encoding="utf-8") as fh:
        raw = fh.read()
    try:
        r = json.loads(raw)
    except ValueError:
        lines.append("%s: NOT JSON: %s" % (nm, raw[:300].replace("\n", " ")))
        continue
    if "error" in r and "id" not in r:
        lines.append("%s: ERROR %s" % (nm, json.dumps(r)[:600]))
        continue
    m = r.get("public_metrics") or {}
    d = r.get("diagnostics") or {}
    if r.get("split_role") == "dev" and r.get("valid"):
        mult = d["net_sharpe_at_cost_multiple"]
        tw = "; ".join("%s %s corr %.5f (%s)" % (t.get("cand_id"), t.get("eval_id"), t.get("correlation"), t.get("seat")) for t in (r.get("behaviour_twins") or []))
        cc = r.get("champion_correlation") or {}
        lines.append("%-22s %s cand %s valid %s health_ok %s cached_from %s | net %.6f se %.4f gross_sharpe %.4f | turnover %.6f gross_exposure %.4f active_fraction %.4f | thirds %s | at 0x,1x,2x,3x cost %s | bp/day gross %.3f cost %.3f net %.3f | breakeven %.1f bp | best5 %.4f | maxdd %.4f | champion corr %s | twins: %s" % (
            nm, r["id"], r["cand_id"], r["valid"], r["health"]["ok"], r.get("cached_from"), r["public_score"], r.get("score_se") or float("nan"), m["gross_sharpe"], m["turnover"], m["gross_exposure"], m["active_fraction"],
            " ".join("%.3f" % v for v in d["net_sharpe_by_third"]), " ".join("%.4f" % mult[k] for k in ("0", "1", "2", "3")),
            d["mean_daily_gross_bp"], d["mean_daily_cost_bp"], d["mean_daily_net_bp"], d["breakeven_cost_bp"], d["share_of_net_return_from_best_5_days"], m["max_drawdown"],
            cc.get("correlation"), tw or "none"))
    else:
        lines.append("%-22s %s" % (nm, json.dumps({k: v for k, v in r.items() if k not in ("series_file",)})[:1800]))
print("\n".join(lines))
