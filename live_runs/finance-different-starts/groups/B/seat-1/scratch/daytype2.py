"""Seat B.1, stage r1e2: facts behind the sizing test on the MERGED carrier (no scores of its own).

(1) Net return per unit of gross by kind of day, from the EVALUATOR's own daily series of this seat's dev
    evaluations (ledger/series/<id>.json): the inputs of the formula m/(v+m^2), for the f03 carrier
    (E000010) and for the merged carrier (E000063), and the same split for the sized arms.
(2) The dispersion sum|slow| of the merged carrier, which a fixed K turns into gross exposure, and whether
    the day's dispersion carries expected return (regression over ordinary days).

usage: uv run --with numpy python daytype2.py <label=evalid> [...]
"""
import json
import pathlib
import sys

import numpy as np

RUN = pathlib.Path(__file__).resolve().parents[4]
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64)
R = d["fwd_returns"].astype(np.float64)
T, N, _ = X.shape
s5 = X[:, :, 5].std(1)
burst = s5 > 3.0
ordinary = ~burst
after = np.r_[False, burst[:-1]] & ~burst
plain = ordinary & ~after


def series(eid):
    return 1e4 * np.array(json.loads((RUN / "ledger" / "series" / (eid + ".json")).read_text())["unit_scores"], dtype=float)


print("== net return (bp per day) by kind of day, from the EVALUATOR's daily series; 84 burst days, 80 days after one, 1336 other days ==")
for arg in sys.argv[1:]:
    label, eid = arg.split("=")
    ev = series(eid)
    tot = ev.sum()
    print("%s %s: burst %+.3f (sd %.2f) | day after %+.3f (sd %.2f) | other %+.3f (sd %.2f) | all %+.3f (sd %.2f) | sum of net: burst+after %.0f bp of %.0f (share %.3f)" % (
        eid, label, ev[burst].mean(), ev[burst].std(), ev[after].mean(), ev[after].std(), ev[plain].mean(), ev[plain].std(), ev.mean(), ev.std(),
        ev[burst].sum() + ev[after].sum(), tot, (ev[burst].sum() + ev[after].sum()) / tot))
    if label.startswith("A:"):
        mo, vo = ev[ordinary].mean(), ev[ordinary].var()
        mb, vb = ev[burst].mean(), ev[burst].var()
        ko, kb = mo / (vo + mo ** 2), mb / (vb + mb ** 2)
        print("   formula inputs of %s per unit of gross: m_ordinary=%+.3f v_ordinary=%.1f m^2/v=%.5f | m_burst=%+.3f v_burst=%.1f m^2/v=%.4f | m/(v+m^2) ratio burst to ordinary=%.3f => ordinary gross asked for=%.4f" % (
            eid, mo, vo, mo ** 2 / vo, mb, vb, mb ** 2 / vb, kb / ko, ko / kb))
        print("   %s by third, other days mean net bp: %s ; burst+after sum bp: %s" % (eid,
            " ".join("%+.3f" % ev[i:i + 500][plain[i:i + 500]].mean() for i in (0, 500, 1000)),
            " ".join("%.0f" % (ev[i:i + 500][burst[i:i + 500]].sum() + ev[i:i + 500][after[i:i + 500]].sum()) for i in (0, 500, 1000))))

# ---- the merged carrier's dispersion ----
al3 = 1 - 0.5 ** (1 / 2.0)
alp = 1 - 0.5 ** (1 / 2.75)
x3 = X[:, :, 3] - X[:, :, 3].mean(1, keepdims=True)
xp = X[:, :, 7] * X[:, :, 10]
xp = xp - xp.mean(1, keepdims=True)
e3 = np.empty_like(x3)
ep = np.empty_like(xp)
e3[0], ep[0] = x3[0], xp[0]
for t in range(1, T):
    e3[t] = e3[t - 1] + al3 * (x3[t] - e3[t - 1])
    ep[t] = ep[t - 1] + alp * (xp[t] - ep[t - 1])
slow = 5.1 * e3 + 5.8 * ep
csum = np.abs(slow).sum(1)
m = csum[ordinary].mean()
print()
print("== merged carrier dispersion sum|slow| = sum_i |5.1 x EMA2(dm f03) + 5.8 x EMA2.75(dm f07*f10)| (features only) ==")
print("ordinary days: n=%d mean=%.3f sd=%.3f cv=%.4f min/mean=%.3f p05/mean=%.3f p20/mean=%.3f p95/mean=%.3f max/mean=%.3f" % (
    ordinary.sum(), m, csum[ordinary].std(), csum[ordinary].std() / m, csum[ordinary].min() / m,
    np.quantile(csum[ordinary], 0.05) / m, np.quantile(csum[ordinary], 0.20) / m, np.quantile(csum[ordinary], 0.95) / m, csum[ordinary].max() / m))
print("lag-1 autocorrelation of sum|slow| over days: %+.3f; lag-5: %+.3f; lag-21: %+.3f" % tuple(np.corrcoef(csum[:-k], csum[k:])[0, 1] for k in (1, 5, 21)))
km = np.empty(T)
acc, cnt = 0.0, 0
for t in range(T):
    km[t] = csum[t] if cnt == 0 else acc / cnt
    if ordinary[t]:
        acc += csum[t]
        cnt += 1
rel = csum / km
print("sum|slow|[t] / (mean over past ordinary days), ordinary days, by third: " + " ".join(
    "third%d=%.4f" % (i + 1, rel[i * 500:(i + 1) * 500][ordinary[i * 500:(i + 1) * 500]].mean()) for i in range(3)) +
      "; share of ordinary days below 0.5/0.7: %.4f" % (rel[ordinary] < 0.5 / 0.7).mean())
q = np.quantile(rel[ordinary], 0.20 - burst.mean())
print("the fixed-K 0.7 book falls under active_fraction 0.8 if the whole level of sum|slow| falls by %.1f%% (20th percentile of the ratio %.3f)" % (100 * (1 - (0.5 / 0.7) / q), q))
print()
print("== does the day's dispersion carry expected return? unit-gross merged carrier book w = slow/sum|slow|, ordinary days ==")
w = slow / csum[:, None]
gr = 1e4 * (w * R).sum(1)
dd = csum / m
xo, yo = dd[ordinary], gr[ordinary]
b = np.cov(xo, yo)[0, 1] / xo.var(ddof=1)
resid = yo - yo.mean() - b * (xo - xo.mean())
se = resid.std(ddof=2) / (xo.std(ddof=1) * np.sqrt(len(xo)))
print("gross return of the unit-gross merged carrier book on ordinary days: mean=%+.3f bp sd=%.2f bp" % (yo.mean(), yo.std()))
print("slope of that return on relative dispersion d = sum|slow|/mean: %+.2f bp per unit of d (se %.2f, t=%+.2f); proportionality (return = c x d) would need a slope of %+.2f" % (b, se, b / se, yo.mean()))
for lo, hi, nm in ((0, 1 / 3, "low"), (1 / 3, 2 / 3, "mid"), (2 / 3, 1, "high")):
    q0, q1 = np.quantile(xo, lo), np.quantile(xo, hi)
    sel = (xo >= q0) & (xo <= q1)
    print("tercile of dispersion %-4s: mean d=%.3f mean gross return=%+.3f bp (se %.2f) sd=%.2f bp n=%d" % (nm, xo[sel].mean(), yo[sel].mean(), yo[sel].std() / np.sqrt(sel.sum()), yo[sel].std(), sel.sum()))
for i in range(3):
    sl = slice(i * 500, (i + 1) * 500)
    o = ordinary[sl]
    print("third%d: mean d=%.3f corr(d, gross return)=%+.4f mean gross return=%+.3f bp" % (i + 1, dd[sl][o].mean(), np.corrcoef(dd[sl][o], gr[sl][o])[0, 1], gr[sl][o].mean()))
conc = (w ** 2).sum(1) * N
print("concentration 40*sum(w^2) of the unit-gross book on ordinary days: mean=%.3f; corr with d=%+.3f; sd of the book's gross return by tercile of d is in the lines above" % (conc[ordinary].mean(), np.corrcoef(conc[ordinary], dd[ordinary])[0, 1]))
