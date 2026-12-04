import json, sys
for fn in sys.argv[1:]:
    try:
        r = json.load(open(fn))
    except Exception as e:
        print(fn, "UNREADABLE", e, open(fn).read()[:1500]); continue
    if r.get("error") or not r.get("valid", False):
        print(fn, "INVALID/ERROR:", json.dumps(r)[:2500]); continue
    dg = r.get("diagnostics") or {}
    cal = dg.get("calibration") or {}
    print("%s id=%s cand=%s split=%s valid=%s health=%s score=%s se=%s" % (fn, r["id"], r["cand_id"], r["split"], r["valid"], r["health"]["ok"], r.get("public_score"), r.get("score_se")))
    if dg:
        print("   auc=%.4f log_score=%.4f cal_intercept=%.3f cal_slope=%.3f ece=%.4f mean_p=%.4f loss_rate=%.4f" % (dg["auc"], dg["log_score"], cal.get("intercept", float('nan')), cal.get("slope", float('nan')), cal.get("expected_calibration_error", float('nan')), cal.get("mean_probability", float('nan')), cal.get("loss_rate", float('nan'))))
        print("   brier_by_year:", " ".join("%s:%.4f" % (k, v) for k, v in dg["brier_by_year"].items()))
    cc = r.get("champion_correlation"); 
    if cc: print("   champion_corr=%s" % cc.get("correlation"), "twins=%s" % r.get("behaviour_twins"))
    for k in ("feedback", "selection_looks_left", "looks_left", "budget"):
        if k in r: print("   %s: %s" % (k, json.dumps(r[k])))
