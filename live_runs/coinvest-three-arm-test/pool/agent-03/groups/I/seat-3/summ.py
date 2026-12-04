"""Print a compact summary of an eval reply (numbers copied from the evaluator's JSON)."""
import json, sys
for path in sys.argv[1:]:
    r = json.load(open(path, encoding="utf-8"))
    if not r.get("valid"):
        print(path, "INVALID", r.get("error"), r.get("policy_violations"), r.get("stderr_tail")); continue
    dg = r.get("diagnostics") or {}
    cal = dg.get("calibration") or {}
    print(f"{r['id']} {path} split={r['split']} score={r.get('public_score')} se={r.get('score_se')} health={r['health']['ok']} auc={dg.get('auc')} log={dg.get('log_score')} cal_int={cal.get('intercept')} cal_slope={cal.get('slope')} ece={cal.get('expected_calibration_error')} meanp={(r.get('public_metrics') or {}).get('mean_probability')}")
    print("   by year:", {k: round(v, 4) for k, v in (dg.get('brier_by_year') or {}).items()})
    print("   champ corr:", r.get("champion_correlation"), "twins:", r.get("behaviour_twins"), "feedback:", r.get("feedback"), "looks:", {k: v for k, v in r.items() if 'look' in k or 'remain' in k or 'budget' in k})
