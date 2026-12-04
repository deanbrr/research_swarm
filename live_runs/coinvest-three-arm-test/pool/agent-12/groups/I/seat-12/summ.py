import json, sys
for f in sys.argv[1:]:
    try:
        r = json.load(open(f))
    except Exception as e:
        print(f, "unreadable", e); print(open(f).read()[:1500]); continue
    if "error" in r and "id" not in r:
        print(f, "ERROR", r["error"]); continue
    dg = r.get("diagnostics") or {}
    cal = dg.get("calibration") or {}
    print("%s %s valid=%s score=%s se=%s health=%s auc=%s log=%s cal_int=%s cal_slope=%s twins=%s" % (f, r.get("id"), r.get("valid"), r.get("public_score"), r.get("score_se"), (r.get("health") or {}).get("ok"), dg.get("auc"), dg.get("log_score"), cal.get("intercept"), cal.get("slope"), r.get("behaviour_twins")))
    if not r.get("valid"):
        print("   error:", r.get("error"), r.get("policy_violations"), (r.get("stderr_tail") or "")[-800:])
