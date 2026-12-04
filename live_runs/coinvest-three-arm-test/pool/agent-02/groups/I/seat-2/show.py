"""Prints the main lines of saved eval replies. Usage: show.py eval_a.json eval_b.json ..."""
import json, sys
for path in sys.argv[1:]:
    r = json.load(open(path))
    if not r.get("valid"):
        print(path, "INVALID", r.get("error"), r.get("policy_violations"), r.get("stderr_tail")); continue
    dg = r["diagnostics"]; cal = dg["calibration"]
    print(f"{path}: id={r['id']} cand={r['cand_id']} score={r['public_score']:.5f} se={r['score_se']:.5f} health={r['health']['ok']} log={dg['log_score']:.4f} auc={dg['auc']:.4f} cal_int={cal['intercept']:.3f} cal_slope={cal['slope']:.3f} ece={cal['expected_calibration_error']:.4f} meanp={cal['mean_probability']:.3f} champ_corr={r['champion_correlation']['correlation']}")
    print("   brier by year: " + " ".join(f"{k}:{v:.4f}" for k, v in dg["brier_by_year"].items()))
    print("   reliability: " + " | ".join(f"[{b['from']:.1f},{b['to']:.1f}) n={b['n']} p={b['mean_probability']:.3f} loss={b['loss_rate']:.3f}" for b in dg["reliability"]))
    print("   decisions: " + " | ".join(f"decline>={x['decline_at']}: declined {x['share_declined']:.3f}, loss accepted {x['loss_rate_accepted'] if x['loss_rate_accepted'] is None else round(x['loss_rate_accepted'],3)}" for x in dg["decisions"]))
    if r.get("behaviour_twins"): print("   twins:", [(t['cand_id'], t['correlation']) for t in r['behaviour_twins']])
