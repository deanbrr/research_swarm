"""Trailing dev windows: does the f01 edge fade inside dev before day 1500? Descriptive, from evaluator series."""
import json, numpy as np
L = "../../../ledger/series/%s.json"
ids = {"f03_daily_incumbent": "E000041", "f03_a025": "E000033", "f00_a025_null": "E000122", "f01_daily": "E000104", "f01_a025": "E000102", "R2_daily": "E000103", "R2_a025": "E000035"}
def ser(e):
    j = json.load(open(L % e)); k = [k for k in j if k != "unit_ids"]
    return np.array(j[k[0]], float)
sh = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(252)
for n, e in ids.items():
    s = ser(e)
    blocks = [sh(s[i:i + 250]) for i in range(0, 1500, 250)]
    print("cell %s (%s): sharpe by 250-day block=[%s] ; last 120 days=%.3f ; last 60 days=%.3f ; min over all 230 sliding 355-day windows=%.3f" % (
        n, e, ", ".join("%.3f" % b for b in blocks), sh(s[-120:]), sh(s[-60:]), min(sh(s[w:w + 355]) for w in range(0, 1146, 5))))
