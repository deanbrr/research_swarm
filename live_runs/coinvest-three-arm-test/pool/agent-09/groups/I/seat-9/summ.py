"""Compact view of evaluator replies saved as eval_*.json (prints what the evaluator returned, nothing computed)."""
import json
import sys

for path in sys.argv[1:]:
    with open(path) as fh:
        txt = fh.read()
    try:
        r = json.loads(txt[txt.index("{"):])
    except Exception as exc:  # noqa: BLE001
        print(path, "UNPARSEABLE", exc, txt[:400])
        continue
    if r.get("error") or not r.get("valid", False):
        print(path, "id", r.get("id"), "valid", r.get("valid"), "error", r.get("error"), r.get("policy_violations"), str(r.get("stderr_tail"))[-800:])
        continue
    dg = r.get("diagnostics") or {}
    cal = dg.get("calibration") or {}
    print(f"{path}: id={r['id']} cand={r['cand_id']} split={r['split']} score={r.get('public_score')} se={r.get('score_se')} health_ok={r['health']['ok']}")
    if dg:
        print(f"   log_score={dg.get('log_score'):.5f} auc={dg.get('auc'):.4f} cal_int={cal.get('intercept'):+.3f} cal_slope={cal.get('slope'):.3f} ece={cal.get('expected_calibration_error'):.4f} mean_p={cal.get('mean_probability'):.4f}")
        by = dg.get("brier_by_year") or {}
        print("   brier_by_year: " + " ".join(f"{k}:{v:.4f}" for k, v in by.items()))
        dec = dg.get("decisions") or []
        print("   decisions: " + " | ".join(f"@{x['decline_at']}: declined {x['share_declined']:.3f}, loss acc {x['loss_rate_accepted']:.3f}" for x in dec))
    cc = r.get("champion_correlation")
    if cc:
        print(f"   champion_correlation={cc.get('correlation')}")
    if r.get("behaviour_twins"):
        print("   behaviour_twins:", r["behaviour_twins"])
    for k in ("feedback", "selection_looks_left", "looks_left", "budget"):
        if k in r:
            print(f"   {k}: {r[k]}")
