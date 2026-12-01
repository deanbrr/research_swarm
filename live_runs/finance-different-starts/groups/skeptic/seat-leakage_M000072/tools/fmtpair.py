"""fmtpair.py <label>: one line from the JSON reply of sharpe_diff_test on stdin."""
import json, sys
d = json.load(sys.stdin)
r = d.get("result", d)
if "error" in d:
    print(sys.argv[1], "ERROR", d["error"]); sys.exit(0)
print("%s: sharpe_challenger=%.4f sharpe_incumbent=%.4f delta=%+.4f se=%.4f z=%+.2f n=%s" % (
    sys.argv[1], r.get("challenger"), r.get("incumbent"), r.get("delta"), r.get("se"), r.get("z"), r.get("n")))
