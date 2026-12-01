"""Seat B.2, stage r1e2: PRIVATE REPLICA red-team of the group's control book on the merged carrier (two-level 0.7).

NOT scores.  (1) timing: the book with older feature rows (fullA_ema_lagtest.py), all four lag combinations;
(2) robustness of the hard-coded numbers, one at a time (slope ratio of the two slow legs, burst threshold,
    burst slope, half-life): how flat is the dev surface around the values used;
(3) the split of the daily net return by 250-day block and kind of day, for the EMA book (A07) and the band's
    paired lead by block.
Output: r1e2/t06_lag_and_blocks.txt
"""
import sys

import numpy as np

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

X, R = rp.load_data()
C = SEAT + "/r1e2/cands/"
out = [rp.HEADER, "== t06 red-team of the control book on the merged carrier, two-level 0.7 (replica) =="]
base = rp.run(rp.load_candidate(C + "fullA_ema_g070.py"), X, R)
out.append(rp.line("A07 (fullA_ema_g070.py)", rp.summary(base)))
out.append("-- 1. timing: fullA_ema_lagtest.py --")
lag = {}
for ls, lb in ((0, 0), (1, 0), (0, 1), (1, 1)):
    r = rp.run(rp.load_candidate(C + "fullA_ema_lagtest.py", LAG_SLOW=ls, LAG_BURST=lb), X, R)
    lag[(ls, lb)] = r
    out.append(rp.line("lag slow %d burst %d" % (ls, lb), rp.summary(r)))
out.append("lag (0,0) against fullA_ema_g070.py: max |daily net difference| = %.2e" % float(np.abs(lag[(0, 0)]["net"] - base["net"]).max()))
burst = X[:, :, 5].std(1) > 3.0
after = np.r_[False, burst[:-1]] & ~burst
after2 = np.r_[False, False, burst[:-2]] & ~burst & ~after
for key in ((0, 0), (1, 0), (0, 1), (1, 1)):
    r = lag[key]
    row = []
    for lab, m in (("burst", burst), ("day after", after), ("2nd day after", after2), ("other", ~burst & ~after & ~after2)):
        row.append("%s n=%d net %+7.2f bp gross %+7.2f turnover %.3f size %.3f" % (lab, m.sum(), r["net"][m].mean() * 1e4, r["gross"][m].mean() * 1e4, r["to"][m].mean(), r["expo"][m].mean()))
    out.append("lag slow %d burst %d by kind of day: %s" % (key[0], key[1], " | ".join(row)))

out.append("-- 2. the hard-coded numbers, one at a time (everything else as in fullA_ema_g070.py) --")
for nm, kw in (("slopes f03:prod 5.1:5.8 (as used)", {}),
               ("slopes 1:1 (5.45, 5.45)", {"SLOPE_F03": 5.45, "SLOPE_PROD": 5.45}),
               ("slopes 0.7:1.3 x (3.57, 7.54)", {"SLOPE_F03": 3.57, "SLOPE_PROD": 7.54}),
               ("slopes 1.3:0.7 x (6.63, 4.06)", {"SLOPE_F03": 6.63, "SLOPE_PROD": 4.06}),
               ("f03 leg alone", {"SLOPE_PROD": 0.0}),
               ("product leg alone", {"SLOPE_F03": 0.0}),
               ("burst slope x 0.5 (2.45)", {"SLOPE_BURST": 2.45}),
               ("burst slope x 2 (9.8)", {"SLOPE_BURST": 9.8}),
               ("no burst leg", {"SLOPE_BURST": 0.0}),
               ("burst threshold 2", {"BURST_SD": 2.0}),
               ("burst threshold 5", {"BURST_SD": 5.0}),
               ("half-life 2.0", {"HL_F03": 2.0, "HL_PROD": 2.0}),
               ("half-life 3.0", {"HL_F03": 3.0, "HL_PROD": 3.0}),
               ("ordinary gross 0.8", {"G_ORD": 0.8}),
               ("ordinary gross 0.6", {"G_ORD": 0.6})):
    out.append(rp.line(nm[:34], rp.summary(rp.run(rp.load_candidate(C + "fullA_ema_g070.py", **kw), X, R))))

out.append("-- 3. by 250-day block and kind of day: A07 (EMA, two-level 0.7), and the band's lead (D07 - A07, D - A) --")
npz = np.load(SEAT + "/r1e2/t03_replica_arms.npz")
other = ~burst & ~after
out.append("block      | A07 Sharpe | A07 net bp/day: all, other days (n), burst days (n), day after (n) | A gross bp on other days | Sharpe D-A | Sharpe D07-A07 | D-A at 2x")
A, D, A07, D07 = (dict(gross=npz[k + "_gross"], to=npz[k + "_to"], net=npz[k + "_net"]) for k in ("A", "D", "A07", "D07"))
dose = []
for b in range(6):
    sl = slice(250 * b, 250 * (b + 1))
    o, bu, af = other[sl], burst[sl], after[sl]
    x = A07["net"][sl]
    dA = rp.sharpe(D["net"][sl]) - rp.sharpe(A["net"][sl])
    d07 = rp.sharpe(D07["net"][sl]) - rp.sharpe(A07["net"][sl])
    d2 = rp.sharpe(D["gross"][sl] - 2 * rp.COST * D["to"][sl]) - rp.sharpe(A["gross"][sl] - 2 * rp.COST * A["to"][sl])
    car = A["gross"][sl][o].mean() * 1e4
    dose.append((car, dA, d07, d2))
    out.append("%4d-%4d | %10.3f | %+6.2f, %+6.2f (%d), %+7.2f (%d), %+7.2f (%d) | %+6.2f | %+.3f | %+.3f | %+.3f" % (
        250 * b, 250 * (b + 1) - 1, rp.sharpe(x), x.mean() * 1e4, x[o].mean() * 1e4, o.sum(), x[bu].mean() * 1e4, bu.sum(), x[af].mean() * 1e4, af.sum(), car, dA, d07, d2))
dose = np.array(dose)
out.append("across the 6 blocks: correlation of the carrier's gross return on other days with the band's lead D-A at 1x: %+.3f ; with D07-A07: %+.3f ; with D-A at 2x: %+.3f (6 points)" % (
    np.corrcoef(dose[:, 0], dose[:, 1])[0, 1], np.corrcoef(dose[:, 0], dose[:, 2])[0, 1], np.corrcoef(dose[:, 0], dose[:, 3])[0, 1]))
txt = "\n".join(out) + "\n"
with open(SEAT + "/r1e2/t06_lag_and_blocks.txt", "w", newline="\n") as fh:
    fh.write(txt)
print(txt)
