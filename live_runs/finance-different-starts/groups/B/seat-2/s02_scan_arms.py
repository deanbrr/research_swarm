"""Seat B.2, step 2: PRIVATE REPLICA scan of the two arms of the first test of M000011.

Arm A (armA_ema.py): half-life scan, to find the control's best half-life and check it is bracketed.
Arm B (armB_band.py): the pre-registered band, H_REL = 0.50, no tuning.
Output: s02_scan_arms.txt.  Not scores.
Run: uv run --no-project --python 3.12 --with numpy --with scipy python -I s02_scan_arms.py
"""
import sys

import numpy as np

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

X, R = rp.load_data()
T = X.shape[0]
out = [rp.HEADER]
A_FILE = SEAT + "/armA_ema.py"
B_FILE = SEAT + "/armB_band.py"

# ---- arm A: half-life scan
out.append("== arm A (EMA of the slow forecast + one-day burst leg, gross 1): half-life scan ==")
HLS = (0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10, 12, 16, 24)
resA = {}
for hl in HLS:
    res = rp.run(rp.load_candidate(A_FILE, HALF_LIFE=float(hl)), X, R)
    resA[hl] = res
    out.append(rp.line("A half-life %g" % hl, rp.summary(res)))
bestA = max(HLS, key=lambda h: rp.sharpe(resA[h]["net"]))
out.append("best half-life of the scan: %g (ends of the grid: %g and %g)" % (bestA, HLS[0], HLS[-1]))
# does the best half-life depend on the third?
for i, sl in enumerate((slice(0, 500), slice(500, 1000), slice(1000, 1500))):
    b = max(HLS, key=lambda h: rp.sharpe(resA[h]["net"][sl]))
    out.append("  third %d: best half-life %g" % (i + 1, b))

# ---- arm B: the pre-registered band
out.append("")
out.append("== arm B (one band on the whole gross-1 target, H_REL = 0.50, state = the evaluator's book) ==")
modB = rp.load_candidate(B_FILE)
resB = rp.run(modB, X, R, state_name="_book")
sB = rp.summary(resB)
out.append(rp.line("B band 0.50", sB))
out.append("state check: max over days and assets of |candidate's _book - evaluator-normalised weights| = %.3e" % resB["state_gap"])
out.append("state check: turnover implied by the candidate's own state = %.12f ; turnover of the replica's arithmetic = %.12f" % (
    resB["state_to"].mean(), resB["to"].mean()))
out.append("band half-width h at the last day = %.6f (H_REL x mean xs sd of the gross-1 slow target)" % (modB.H_REL * modB._sd_sum / modB._rows))
out.append("days with gross above 0.999 (the cap binds or the book is full): %d of %d ; smallest gross after day 0: %.4f" % (
    int((resB["expo"] > 0.999).sum()), T, resB["expo"][1:].min()))

# ---- the comparison of the first test
sA = rp.summary(resA[bestA])
out.append("")
out.append("== first test in the replica: B against the best A (half-life %g) ==" % bestA)
out.append("relative difference in net Sharpe (B / A - 1): %+.2f%%" % (100 * (sB["net"] / sA["net"] - 1)))
out.append("by third: " + " ".join("%+.2f%%" % (100 * (b / a - 1)) for a, b in zip(sA["thirds"], sB["thirds"])))
out.append("at 0x, 1x, 2x, 3x the cost rate: " + " ".join("%+.2f%%" % (100 * (b / a - 1)) for a, b in zip(sA["mult"], sB["mult"])))
for hl in HLS:
    s = rp.summary(resA[hl])
    out.append("  B against A half-life %-4g: %+.2f%%" % (hl, 100 * (sB["net"] / s["net"] - 1)))


def paired(a, b, nboot=3000, block=5, seed=0):
    rng = np.random.default_rng(seed)
    n = len(a)
    nb = n // block
    idx0 = np.arange(nb * block).reshape(nb, block)
    diffs = np.empty(nboot)
    for i in range(nboot):
        pick = idx0[rng.integers(0, nb, nb)].ravel()
        diffs[i] = rp.sharpe(b[pick]) - rp.sharpe(a[pick])
    return rp.sharpe(b) - rp.sharpe(a), diffs.std()


dS, se = paired(resA[bestA]["net"], resB["net"])
out.append("block bootstrap of the paired difference (blocks of 5 days, 3000 draws): difference %+.4f, se %.4f, z %.2f ; correlation of the two daily series %.4f" % (
    dS, se, dS / se, np.corrcoef(resA[bestA]["net"], resB["net"])[0, 1]))

# ---- where the difference comes from: burst days, the day after, every other day
burst = X[:, :, 5].std(1) > 3.0
after = np.r_[False, burst[:-1]] & ~burst
other = ~burst & ~after
out.append("")
out.append("== where the two arms differ (sums over the 1500 days, in bp) ==")
out.append("day type      days   A gross   A cost    A net  | B gross   B cost    B net  | A turnover/day B turnover/day | A gross expo  B gross expo")
a = resA[bestA]
for nm, m in (("burst day", burst), ("day after", after), ("other days", other), ("all days", np.ones(T, bool))):
    out.append("%-12s %5d %9.1f %8.1f %8.1f | %8.1f %8.1f %8.1f | %14.4f %14.4f | %12.4f %12.4f" % (
        nm, m.sum(), 1e4 * a["gross"][m].sum(), 1e4 * (a["gross"] - a["net"])[m].sum(), 1e4 * a["net"][m].sum(),
        1e4 * resB["gross"][m].sum(), 1e4 * (resB["gross"] - resB["net"])[m].sum(), 1e4 * resB["net"][m].sum(),
        a["to"][m].mean(), resB["to"][m].mean(), a["expo"][m].mean(), resB["expo"][m].mean()))
out.append("variance of the daily net return by day type (share of the total sum of squares): A burst %.3f after %.3f other %.3f | B burst %.3f after %.3f other %.3f" % (
    (a["net"][burst] ** 2).sum() / (a["net"] ** 2).sum(), (a["net"][after] ** 2).sum() / (a["net"] ** 2).sum(), (a["net"][other] ** 2).sum() / (a["net"] ** 2).sum(),
    (resB["net"][burst] ** 2).sum() / (resB["net"] ** 2).sum(), (resB["net"][after] ** 2).sum() / (resB["net"] ** 2).sum(), (resB["net"][other] ** 2).sum() / (resB["net"] ** 2).sum()))

# ---- cold start: what a held-out split does (first call late, whole history, empty book)
out.append("")
out.append("== cold start as on a held-out split: first call at day 1000 with the whole history, empty book ==")
a2 = rp.run(rp.load_candidate(A_FILE, HALF_LIFE=float(bestA)), X, R, first=1000)
out.append("arm A: max |weights from a start at day 1000 - weights from a start at day 0| over days 1000-1499 = %.3e (a pure function of the history gives 0)" % (
    np.abs(a2["W"] - resA[bestA]["W"][1000:]).max()))
b2 = rp.run(rp.load_candidate(B_FILE), X, R, first=1000, state_name="_book")
gap = np.abs(b2["W"] - resB["W"][1000:]).sum(1)
out.append("arm B: L1 distance between the book started empty at day 1000 and the book started at day 0, after k days: " + " ".join(
    "k=%d:%.4f" % (k, gap[k]) for k in (0, 1, 2, 5, 10, 20, 40, 80, 160, 320, 499)))
out.append("arm B from day 1000: " + rp.line("", rp.summary(b2)).strip())
out.append("arm B from day 0, days 1000-1499 only: net %.4f turnover %.4f" % (rp.sharpe(resB["net"][1000:]), resB["to"][1000:].mean()))
out.append("arm A from day 1000: " + rp.line("", rp.summary(a2)).strip())

txt = "\n".join(out) + "\n"
with open(SEAT + "/s02_scan_arms.txt", "w") as fh:
    fh.write(txt)
print(txt)
