"""Seat B.2, stage r1e2, step Y2: PRIVATE REPLICA scan of the CONTROL arm only (fullA_ema.py) on the full carrier.

NOT scores, NOT evidence of a score: a scanning aid, as PROBLEM.md allows.  The leap arm is NOT run here.
1. single EMA half-life for the whole slow forecast (HL_F03 = HL_PROD), gross 1: must bracket its optimum;
2. per-leg half-lives (HL_F03 x HL_PROD grid), gross 1: does a per-leg control beat the single half-life?
3. from the best control at gross 1: mean and variance of the daily net return by kind of day, and what the
   two-state formula of M000010 (seat B.1's prediction method) gives for an ordinary-day gross of 0.7:
   the control's ordinary days scaled by g, its burst days kept at gross 1.
Output: r1e2/t02_scan_control.txt
"""
import sys

import numpy as np

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

X, R = rp.load_data()
A = SEAT + "/r1e2/cands/fullA_ema.py"
out = [rp.HEADER, "== t02 control arm (EMA) on the FULL carrier: replica scan of the half-lives (leap arm not run) =="]

out.append("-- 1. single half-life (HL_F03 = HL_PROD), gross 1 --")
single = {}
for hl in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0):
    res = rp.run(rp.load_candidate(A, HL_F03=hl, HL_PROD=hl), X, R)
    s = rp.summary(res)
    single[hl] = (s, res)
    out.append(rp.line("A single half-life %.1f" % hl, s))
best1 = max(single, key=lambda k: single[k][0]["net"])
out.append("best single half-life: %.1f (net %.4f) ; at the end of the grid: %s" % (best1, single[best1][0]["net"], best1 in (0.0, 8.0)))
order = sorted(single, key=lambda k: -single[k][0]["net"])
out.append("ranking: " + " ".join("%.1f:%.4f" % (k, single[k][0]["net"]) for k in order))

out.append("-- 2. per-leg half-lives, gross 1: net (rows HL_F03, columns HL_PROD) --")
g3 = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
gp = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
grid = {}
out.append("HL_F03\\HL_PROD " + " ".join("%7.1f" % b for b in gp))
for a in g3:
    row = []
    for b in gp:
        s = rp.summary(rp.run(rp.load_candidate(A, HL_F03=a, HL_PROD=b), X, R))
        grid[(a, b)] = s
        row.append("%7.4f" % s["net"])
    out.append("%14.1f " % a + " ".join(row))
best2 = max(grid, key=lambda k: grid[k]["net"])
out.append("best per-leg pair: HL_F03 %.1f HL_PROD %.1f (net %.4f) against the best single half-life %.1f (net %.4f): %+.2f%% ; on the edge of the grid: %s" % (
    best2[0], best2[1], grid[best2]["net"], best1, single[best1][0]["net"], 100 * (grid[best2]["net"] / single[best1][0]["net"] - 1),
    best2[0] in (g3[0], g3[-1]) or best2[1] in (gp[0], gp[-1])))

out.append("-- 3. two-state formula for the sizing (control arm at its best single half-life, gross 1) --")
s, res = single[best1]
net = res["net"]
burst = X[:, :, 5].std(1) > 3.0
after = np.r_[False, burst[:-1]] & ~burst
other = ~burst & ~after
bp = 1e4
for nm, m in (("burst days", burst), ("day after a burst", after), ("other days", other), ("ordinary days (all non-burst)", ~burst)):
    x = net[m] * bp
    out.append("%-30s n=%4d mean=%+8.3f bp sd=%7.3f bp var=%9.1f bp^2 t=%+6.2f | gross %+8.3f bp cost %6.3f bp turnover %.4f" % (
        nm, m.sum(), x.mean(), x.std(ddof=1), x.var(ddof=1), x.mean() / x.std(ddof=1) * np.sqrt(m.sum()),
        res["gross"][m].mean() * bp, (res["gross"][m] - net[m]).mean() * bp, res["to"][m].mean()))
mo, vo = net[~burst].mean() * bp, net[~burst].var(ddof=1) * bp * bp
mb, vb = net[burst].mean() * bp, net[burst].var(ddof=1) * bp * bp
ko, kb = mo / (vo + mo * mo), mb / (vb + mb * mb)
out.append("m/(v+m^2): ordinary %.6f burst %.6f -> ratio burst/ordinary %.2f -> ordinary gross the formula asks for with burst days at the cap: %.3f ; m^2/v ordinary %.4f burst %.3f" % (
    ko, kb, kb / ko, ko / kb, mo * mo / vo, mb * mb / vb))
base = rp.sharpe(net)
thirds = np.array_split(np.arange(len(net)), 3)
for g in (0.9, 0.8, 0.7, 0.6, 0.5):
    scaled = np.where(burst, net, g * net)
    row = []
    for idx in thirds:
        row.append("%+.1f%%" % (100 * (rp.sharpe(scaled[idx]) / rp.sharpe(net[idx]) - 1)))
    out.append("two-state formula, ordinary gross %.1f: predicted gain over gross 1 %+.2f%% (Sharpe %.4f against %.4f) ; by third %s" % (
        g, 100 * (rp.sharpe(scaled) / base - 1), rp.sharpe(scaled), base, " ".join(row)))
txt = "\n".join(out) + "\n"
with open(SEAT + "/r1e2/t02_scan_control.txt", "w") as fh:
    fh.write(txt)
print(txt)
