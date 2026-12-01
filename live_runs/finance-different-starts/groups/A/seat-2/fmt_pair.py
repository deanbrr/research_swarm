"""Print one line from the JSON reply of `swarm stats sharpe_diff_test` (values copied, not recomputed)."""

import json
import sys

path, label, part, chal, inc = sys.argv[1:6]
with open(path) as fh:
    raw = fh.read()
try:
    d = json.loads(raw)
except Exception:
    print("%s %s: could not parse reply: %s" % (label, part, raw[:300].replace("\n", " ")))
    sys.exit(0)
if "error" in d:
    print("%s %s: error: %s" % (label, part, d["error"]))
    sys.exit(0)
r = d["result"]
print("%s %s challenger=%s incumbent=%s sharpe_challenger=%+.4f sharpe_incumbent=%+.4f delta=%+.4f se=%.4f "
      "z=%+.3f p_one_sided=%.4f df=%s n=%d method=%s"
      % (label, part, chal, inc, r["challenger"], r["incumbent"], r["delta"], r["se"], r["z"], r["p_one_sided"],
         r["df"], r["n"], r["method"]))
