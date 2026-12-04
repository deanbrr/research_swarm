"""Prints a compact summary of an evaluator reply (numbers copied from the reply, nothing recomputed)."""
import json
import sys

path, name = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as f:
    txt = f.read()
try:
    r = json.loads(txt)
except Exception:
    print("NOT JSON:", txt[-1500:])
    sys.exit(1)
if "error" in r and r.get("id") is None:
    print("ERROR:", json.dumps(r)[:1500])
    sys.exit(1)
line = "%s %s split=%s valid=%s health_ok=%s" % (name, r.get("id"), r.get("split"), r.get("valid"), (r.get("health") or {}).get("ok"))
print(line)
if not r.get("valid"):
    print("  error:", r.get("error"), "| stderr:", str(r.get("stderr_tail"))[-800:])
    sys.exit(0)
if r.get("split_role") == "dev":
    dg = r["diagnostics"]
    cal = dg["calibration"]
    print("  score %.6f se %.6f | auc %.4f | log %.4f | cal intercept %.3f slope %.3f ece %.4f | mean p %.4f" % (
        r["public_score"], r["score_se"], dg["auc"], dg["log_score"], cal["intercept"], cal["slope"],
        cal["expected_calibration_error"], cal["mean_probability"]))
    by = dg["brier_by_year"]
    print("  brier by year: " + " ".join("%s:%.4f" % (k, by[k]) for k in sorted(by, key=int)))
    cc = r.get("champion_correlation") or {}
    print("  champion corr %s | twins %s" % (cc.get("correlation"), json.dumps(r.get("behaviour_twins"))[:300]))
else:
    keep = {k: v for k, v in r.items() if k not in ("diagnostics",)}
    print(json.dumps(keep, indent=1)[:3000])
