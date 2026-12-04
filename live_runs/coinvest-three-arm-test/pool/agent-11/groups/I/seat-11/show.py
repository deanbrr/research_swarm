"""Print the key numbers of evaluation replies (JSON files written by `swarm eval`)."""
import json
import sys

for path in sys.argv[1:]:
    r = json.load(open(path, encoding="utf-8"))
    if r.get("error") and not r.get("valid", False):
        print(path, "INVALID", r.get("error"), r.get("policy_violations"), (r.get("stderr_tail") or "")[-1500:])
        continue
    dg = r.get("diagnostics") or {}
    cal = dg.get("calibration") or {}
    by = dg.get("brier_by_year") or {}
    print("%s id %s cand %s valid %s health %s" % (path, r.get("id"), r.get("cand_id"), r.get("valid"), (r.get("health") or {}).get("ok")))
    print("  score %.6f se %.6f  auc %.4f  log %.4f  cal intercept %+.3f slope %.3f ece %.4f  mean p %.4f" % (
        r.get("public_score"), r.get("score_se") or float("nan"), dg.get("auc", float("nan")), dg.get("log_score", float("nan")),
        cal.get("intercept", float("nan")), cal.get("slope", float("nan")), cal.get("expected_calibration_error", float("nan")),
        cal.get("mean_probability", float("nan"))))
    print("  brier by year: " + " ".join("%s:%.4f" % (k, v) for k, v in by.items()))
    print("  champion corr %s  twins %s" % ((r.get("champion_correlation") or {}).get("correlation"), r.get("behaviour_twins")))
    for k in ("paired", "vs_champion", "feedback", "selection_looks_left", "looks_left"):
        if k in r:
            print("  %s: %s" % (k, json.dumps(r[k])))
