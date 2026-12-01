"""Seat B.2, step 4: PRIVATE REPLICA check of armB_band_neutral.py (the dollar-neutral band).  Not scores.
State check, cold start, and how the last 250 dev days (where the slow leg is weak, M000006) look for each arm.
Output: s04_neutral_check.txt
"""
import sys

import numpy as np

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

X, R = rp.load_data()
T = X.shape[0]
out = [rp.HEADER]
files = {"A EMA 2.75": ("armA_ema.py", None), "B band 0.50": ("armB_band.py", "_book"), "C band on slow + burst leg": ("armC_band_overlay.py", None),
         "Bn dollar-neutral band 0.50": ("armB_band_neutral.py", "_book")}
res = {}
for nm, (f, st) in files.items():
    res[nm] = rp.run(rp.load_candidate(SEAT + "/" + f), X, R, state_name=st)
    out.append(rp.line(nm, rp.summary(res[nm])))
bn = res["Bn dollar-neutral band 0.50"]
out.append("dollar-neutral band, state check: max |_book - evaluator-normalised weights| = %.3e ; turnover implied by the state %.12f ; turnover of the arithmetic %.12f" % (
    bn["state_gap"], bn["state_to"].mean(), bn["to"].mean()))
out.append("dollar-neutral band: largest |sum of the day's band moves| is removed by construction; smallest gross after day 0 = %.4f ; days with gross below 0.5: %d" % (
    bn["expo"][1:].min(), int((bn["expo"] < 0.5 - 1e-9).sum())))
b2 = rp.run(rp.load_candidate(SEAT + "/armB_band_neutral.py"), X, R, first=1000, state_name="_book")
gap = np.abs(b2["W"] - bn["W"][1000:]).sum(1)
out.append("dollar-neutral band, cold start at day 1000: L1 distance to the book started at day 0 after k days: " + " ".join(
    "k=%d:%.4f" % (k, gap[k]) for k in (0, 5, 10, 20, 40, 80)) + " ; gross on the first 3 days: " + " ".join("%.3f" % v for v in b2["expo"][:3]))
b3 = rp.run(rp.load_candidate(SEAT + "/armB_band.py"), X, R, first=1000)
out.append("band as specified, cold start at day 1000: gross on the first 3 days: " + " ".join("%.3f" % v for v in b3["expo"][:3]))
out.append("")
out.append("== sub-periods (replica): net Sharpe by 250-day block, and at twice the cost rate ==")
for nm in files:
    r = res[nm]
    blocks = [rp.sharpe(r["net"][i:i + 250]) for i in range(0, T, 250)]
    blocks2 = [rp.sharpe((r["gross"] - 2 * rp.COST * r["to"])[i:i + 250]) for i in range(0, T, 250)]
    out.append("%-30s 1x: %s | 2x: %s" % (nm, " ".join("%6.3f" % v for v in blocks), " ".join("%6.3f" % v for v in blocks2)))
txt = "\n".join(out) + "\n"
with open(SEAT + "/s04_neutral_check.txt", "w") as fh:
    fh.write(txt)
print(txt)
