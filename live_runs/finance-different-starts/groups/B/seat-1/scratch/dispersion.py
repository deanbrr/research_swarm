"""Seat B.1: facts about the DATA behind the fixed-scale book (no scores).

(1) How does sum|F| of the carrier (5.1 x EMA half-life 2 of demeaned f03) move over the dev period, day to
    day and by block? That is what a fixed K turns into gross exposure.
(2) Does the day's carrier dispersion carry expected return, as "the scale of a forecast is the scale of its
    expected return" needs? Regression, over ordinary days, of the unit-gross carrier book's gross return on the
    day's relative dispersion.
(3) Net return per unit of gross by kind of day, recomputed from the EVALUATOR's own daily series of arm A
    (ledger/series/E000010.json), so that the formula inputs do not rest on the private replica.

usage: uv run --with numpy python dispersion.py
"""
import json
import pathlib

import numpy as np

RUN = pathlib.Path(__file__).resolve().parents[4]
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
d = np.load(DATA)
X = d["features"].astype(np.float64)
R = d["fwd_returns"].astype(np.float64)
T, N, _ = X.shape
x3 = X[:, :, 3] - X[:, :, 3].mean(1, keepdims=True)
al = 1 - 0.5 ** (1 / 2.0)
ema = np.empty_like(x3)
ema[0] = x3[0]
for t in range(1, T):
    ema[t] = al * x3[t] + (1 - al) * ema[t - 1]
csum = np.abs(5.1 * ema).sum(1)
s5 = X[:, :, 5].std(1)
burst = s5 > 3.0
ordinary = ~burst
after = np.r_[False, burst[:-1]] & ~burst
plain = ordinary & ~after

print("== carrier dispersion sum|F| = sum_i |5.1 x EMA2(demeaned f03)| on the public dev split (a fact about the features, no scores) ==")
m = csum[ordinary].mean()
print("ordinary days: n=%d mean=%.3f sd=%.3f cv=%.4f min/mean=%.3f p05/mean=%.3f p20/mean=%.3f p95/mean=%.3f max/mean=%.3f" % (
    ordinary.sum(), m, csum[ordinary].std(), csum[ordinary].std() / m, csum[ordinary].min() / m,
    np.quantile(csum[ordinary], 0.05) / m, np.quantile(csum[ordinary], 0.20) / m, np.quantile(csum[ordinary], 0.95) / m, csum[ordinary].max() / m))
print("lag-1 autocorrelation of sum|F| over days: %+.3f; lag-5: %+.3f; lag-21: %+.3f" % tuple(
    np.corrcoef(csum[:-k], csum[k:])[0, 1] for k in (1, 5, 21)))
print("mean of sum|F| by 250-day block relative to the dev mean: " + " ".join(
    "b%d=%.3f" % (i, csum[i * 250:(i + 1) * 250].mean() / csum.mean()) for i in range(6)))
print("mean of sum|F| by third relative to the dev mean: " + " ".join(
    "third%d=%.3f" % (i + 1, csum[i * 500:(i + 1) * 500].mean() / csum.mean()) for i in range(3)))
# what the fixed-K book's ordinary gross is: 0.7 * csum[t] / (mean of csum over past ordinary days)
km = np.empty(T)
acc = 0.0
cnt = 0
for t in range(T):
    km[t] = csum[t] if cnt == 0 else acc / cnt
    if ordinary[t]:
        acc += csum[t]
        cnt += 1
rel = csum / km
print("sum|F|[t] / (mean over past ordinary days), ordinary days: by third " + " ".join(
    "third%d=%.4f" % (i + 1, rel[i * 500:(i + 1) * 500][ordinary[i * 500:(i + 1) * 500]].mean()) for i in range(3)) +
      "; share of ordinary days below 0.5/0.7=0.714: %.4f; below 0.5/0.6=0.833: %.4f" % ((rel[ordinary] < 0.5 / 0.7).mean(), (rel[ordinary] < 0.5 / 0.6).mean()))
print("level of sum|F| that would be needed to bring the active_fraction of the 0.7 book under 0.8: the 20th percentile of the ratio is %.3f, so a fall of the whole level by %.1f%%" % (
    np.quantile(rel[ordinary], 0.20 - burst.mean()), 100 * (1 - (0.5 / 0.7) / np.quantile(rel[ordinary], 0.20 - burst.mean()))))

print()
print("== does the day's dispersion carry expected return? unit-gross carrier book w = EMA/sum|EMA|, ordinary days ==")
w = ema / np.abs(ema).sum(1, keepdims=True)
gr = 1e4 * (w * R).sum(1)
dd = csum / m
xo, yo = dd[ordinary], gr[ordinary]
b = np.cov(xo, yo)[0, 1] / xo.var(ddof=1)
resid = yo - yo.mean() - b * (xo - xo.mean())
se = resid.std(ddof=2) / (xo.std(ddof=1) * np.sqrt(len(xo)))
print("gross return of the unit-gross carrier book on ordinary days: mean=%+.3f bp sd=%.2f bp" % (yo.mean(), yo.std()))
print("slope of that return on relative dispersion d = sum|F|/mean: %+.2f bp per unit of d (se %.2f, t=%+.2f); proportionality (return = c x d) would need a slope of %+.2f" % (b, se, b / se, yo.mean()))
for lo, hi, nm in ((0, 1 / 3, "low"), (1 / 3, 2 / 3, "mid"), (2 / 3, 1, "high")):
    q0, q1 = np.quantile(xo, lo), np.quantile(xo, hi)
    sel = (xo >= q0) & (xo <= q1)
    print("tercile of dispersion %-4s: mean d=%.3f mean gross return=%+.3f bp (se %.2f) n=%d" % (nm, xo[sel].mean(), yo[sel].mean(), yo[sel].std() / np.sqrt(sel.sum()), sel.sum()))
for i in range(3):
    sl = slice(i * 500, (i + 1) * 500)
    o = ordinary[sl]
    print("third%d: mean d=%.3f corr(d, gross return)=%+.4f mean gross return=%+.3f bp" % (i + 1, dd[sl][o].mean(), np.corrcoef(dd[sl][o], gr[sl][o])[0, 1], gr[sl][o].mean()))

print()
print("== net return per unit of gross by kind of day, from the EVALUATOR's daily series of arm A (E000010, gross 1 every day) ==")
ev = 1e4 * np.array(json.loads((RUN / "ledger" / "series" / "E000010.json").read_text())["unit_scores"], dtype=float)
for nm, mk in (("burst days", burst), ("ordinary days (all)", ordinary), ("ordinary: day after a burst", after), ("ordinary: other", plain)):
    print("%-28s n=%4d mean_net=%+8.3f bp sd=%6.3f bp var=%8.2f bp^2 m^2/v=%.5f m/(v+m^2)=%.6f" % (
        nm, mk.sum(), ev[mk].mean(), ev[mk].std(), ev[mk].var(), ev[mk].mean() ** 2 / ev[mk].var(), ev[mk].mean() / (ev[mk].var() + ev[mk].mean() ** 2)))
ko = ev[ordinary].mean() / (ev[ordinary].var() + ev[ordinary].mean() ** 2)
kb = ev[burst].mean() / (ev[burst].var() + ev[burst].mean() ** 2)
print("ratio of m/(v+m^2), burst to ordinary = %.3f; ordinary gross the formula asks for with burst days at the cap = %.4f" % (kb / ko, ko / kb))
print("burst days per third: %d %d %d" % tuple(burst[i * 500:(i + 1) * 500].sum() for i in range(3)))
