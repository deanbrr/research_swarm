"""Seat B.2, stage r1e2: the timing audit of the control book on the merged carrier, from the EVALUATOR's own daily
net series of this seat's evaluations (ledger/series/<eval id>.json): split by kind of day and by 250-day block.
Kind of day from the public feature panel alone (burst day = cross-sectional sd of f05 above 3).
Also writes the argument files of the paired tests (r1e2/pairs2/) and their index.
Output: r1e2/t07_lag_audit.txt .  The numbers are descriptions of the evaluator's series, not new scores.
"""
import json
import math
import os

import numpy as np

RUN = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
SEAT = RUN + "/groups/B/seat-2"
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"

ARMS = [("A07", "fullA_ema_g070", "the control book: EMA 2.5 of f03 and f07*f10, f05 burst leg, ordinary gross 0.7, burst gross 1"),
        ("LAGS", "fullA_ema_lagtest_slow", "the same, slow legs one day older, burst leg on time"),
        ("LAG", "fullA_ema_lagtest", "the same, every feature row one day older"),
        ("A", "fullA_ema", "the control book at gross 1 every day"),
        ("D", "fullD_band", "the band book, target gross 1"),
        ("D07", "fullD_band_g070", "the band book, ordinary target gross 0.7")]


def sharpe(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean() / x.std(ddof=1) * math.sqrt(252.0))


f05 = np.load(DATA)["features"][:, :, 5]
burst = f05.std(1) > 3.0
after = np.r_[False, burst[:-1]] & ~burst
after2 = np.r_[False, False, burst[:-2]] & ~burst & ~after
rest = ~burst & ~after & ~after2
ser, eid = {}, {}
for k, f, _ in ARMS:
    with open(SEAT + "/r1e2/evals/%s.json" % f, encoding="utf-8") as fh:
        r = json.load(fh)
    assert r["seat"] == "B.2"
    with open(RUN + "/ledger/series/%s.json" % r["id"], encoding="utf-8") as fh:
        obj = json.load(fh)
    assert obj["unit_ids"][0] == "d00000" and len(obj["unit_scores"]) == 1500
    ser[k] = np.asarray(obj["unit_scores"], dtype=np.float64)
    eid[k] = r["id"]

out = ["== t07 timing audit of the control book on the merged carrier: the evaluator's daily net series by kind of day ==",
       "kinds of day (features only): burst days %d, day after a burst %d, second day after %d, all other days %d" % (burst.sum(), after.sum(), after2.sum(), rest.sum())]
for k, f, desc in ARMS[:3]:
    x = ser[k] * 1e4
    out.append("%-4s %s (%s): Sharpe of the series %.4f ; mean net bp a day: burst days %+.2f | day after %+.2f | second day after %+.2f | other days %+.2f | all %+.3f ; sum bp: burst %+.0f, day after %+.0f, second day after %+.0f, other %+.0f" % (
        k, eid[k], desc, sharpe(ser[k]), x[burst].mean(), x[after].mean(), x[after2].mean(), x[rest].mean(), x.mean(),
        x[burst].sum(), x[after].sum(), x[after2].sum(), x[rest].sum()))
out.append("")
out.append("-- the control book A07 (%s) by 250-day block: Sharpe of the block ; mean net bp a day on burst days (n), on the day after (n), on all other days (n) --" % eid["A07"])
plain = ~burst & ~after
for b in range(6):
    sl = slice(250 * b, 250 * (b + 1))
    x = ser["A07"][sl] * 1e4
    bu, af, pl = burst[sl], after[sl], plain[sl]
    out.append("days %4d-%4d: block Sharpe %.3f ; burst days %+.2f (%d) ; day after %+.2f (%d) ; other days %+.2f (%d) ; share of the block's net return from other days %.2f" % (
        250 * b, 250 * (b + 1) - 1, sharpe(ser["A07"][sl]), x[bu].mean(), bu.sum(), x[af].mean(), af.sum(), x[pl].mean(), pl.sum(), x[pl].sum() / x.sum()))
out.append("")
out.append("-- the band's lead by 250-day block (difference of the block Sharpe ratios of the evaluator's series): D (%s) - A (%s) ; D07 (%s) - A07 (%s) --" % (eid["D"], eid["A"], eid["D07"], eid["A07"]))
for b in range(6):
    sl = slice(250 * b, 250 * (b + 1))
    out.append("days %4d-%4d: D - A %+.3f ; D07 - A07 %+.3f ; other-day mean net of A in the block %+.2f bp" % (
        250 * b, 250 * (b + 1) - 1, sharpe(ser["D"][sl]) - sharpe(ser["A"][sl]), sharpe(ser["D07"][sl]) - sharpe(ser["A07"][sl]), (ser["A"][sl] * 1e4)[plain[sl]].mean()))
txt = "\n".join(out) + "\n"
with open(SEAT + "/r1e2/t07_lag_audit.txt", "w", encoding="utf-8", newline="\n") as fh:
    fh.write(txt)
print(txt)

os.makedirs(SEAT + "/r1e2/pairs2", exist_ok=True)
index = []
cuts = [0, 500, 1000, 1500]
for label, a, b in (("LAGS_vs_A07", "LAGS", "A07"), ("LAG_vs_A07", "LAG", "A07"), ("LAG_vs_LAGS", "LAG", "LAGS")):
    for pn, lo, hi in [("all", 0, 1500)] + [("t%d" % (i + 1), cuts[i], cuts[i + 1]) for i in range(3)]:
        name = "%s__k1__%s" % (label, pn)
        with open(SEAT + "/r1e2/pairs2/%s.json" % name, "w") as fh:
            json.dump({"challenger": [float(v) for v in ser[a][lo:hi]], "incumbent": [float(v) for v in ser[b][lo:hi]], "periods_per_year": 252.0}, fh)
        index.append("%s\tevaluator series %s vs %s\t%s" % (name, eid[a], eid[b], pn))
with open(SEAT + "/r1e2/pairs2/INDEX.txt", "w", newline="\n") as fh:
    fh.write("\n".join(index) + "\n")
print(len(index), "argument files written")
