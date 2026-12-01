"""Seat B.1, stage r1e2: WHAT-IF arithmetic on the evaluator's own daily series (no evaluation, no score).

Question: the sizing gain of the two-level book is in-sample for the mean return of each kind of day.
By how much does it change if, out of sample, the carrier or the burst leg earns a different multiple
of what it earned on dev?

Method: take the evaluator's daily net series of the gross-1 book (E000063) and of the two-level
0.7 book (E000065) of the merged forecast. Shift the MEAN of each kind of day, leaving every day's
deviation from that mean (the noise, the costs, the trips) exactly as it was:
    ordinary days:  gross-1 book  - (1 - kc) * mu_c          two-level book  - 0.7 * (1 - kc) * mu_c
    burst days:     both books    - (1 - kb) * mu_b
mu_c = mean gross return of the unit-gross carrier book on ordinary days, mu_b = mean gross return on
burst days (both from a replay of the gross-1 candidate, whose daily net series equals the evaluator's).
kc, kb = multiple of the dev alpha of the carrier and of the burst leg. (kc, kb) = (1, 1) is dev itself.
The Sharpe ratios printed are those of the shifted series: hypothetical, NOT evaluator scores.

usage: uv run --with numpy python whatif.py
"""
import json
import pathlib

import numpy as np

RUN = pathlib.Path(__file__).resolve().parents[4]
HERE = pathlib.Path(__file__).resolve().parent
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
ANN = np.sqrt(252.0)
X = np.load(DATA)["features"].astype(np.float64)
burst = X[:, :, 5].std(1) > 3.0
ordinary = ~burst


def series(eid):
    return 1e4 * np.array(json.loads((RUN / "ledger" / "series" / (eid + ".json")).read_text())["unit_scores"], dtype=float)


def sh(x):
    return x.mean() / x.std(ddof=1) * ANN


A = series("E000063")
S = series("E000065")
rep = np.load(HERE / "replica_m_armA_norm.npz")
print("== what-if on the evaluator's daily series of E000063 (merged forecast, gross 1 daily) and E000065 (two-level 0.7) ==")
print("replay of the gross-1 candidate against the evaluator's series: max abs difference of daily net = %.2e" % np.abs(rep["net"] * 1e4 - A).max())
gr = 1e4 * rep["gross_ret"]
mu_c = gr[ordinary].mean()
mu_b = gr[burst].mean()
print("mu_c (mean gross return of the unit-gross book on the 1416 ordinary days) = %.3f bp; mu_b (on the 84 burst days) = %.3f bp" % (mu_c, mu_b))
print("unshifted: Sharpe of E000063 series = %.4f, of E000065 series = %.4f, gain = %+.2f%%" % (sh(A), sh(S), 100 * (sh(S) / sh(A) - 1)))
print()
print("kc = multiple of the dev carrier alpha, kb = multiple of the dev burst alpha; hypothetical Sharpe of the shifted series (NOT scores)")
print("kc    kb    gross-1 book   two-level 0.7   gain of the two-level book")
for kc, kb in ((1.0, 1.0), (1.5, 1.0), (0.75, 1.0), (0.5, 1.0), (0.25, 1.0), (0.0, 1.0), (1.0, 0.75), (1.0, 0.5), (1.0, 0.25), (1.0, 0.0), (0.5, 0.5), (1.5, 0.5), (0.0, 0.5)):
    a = A - np.where(ordinary, (1 - kc) * mu_c, (1 - kb) * mu_b)
    s = S - np.where(ordinary, 0.7 * (1 - kc) * mu_c, (1 - kb) * mu_b)
    print("%.2f  %.2f  %8.4f       %8.4f        %+7.2f%%   (difference %+.4f)" % (kc, kb, sh(a), sh(s), 100 * (sh(s) / sh(a) - 1) if sh(a) > 0 else float("nan"), sh(s) - sh(a)))
# break-even: the burst multiple below which the two-level book stops beating gross 1, at kc = 1
lo, hi = 0.0, 1.0
for _ in range(50):
    mid = 0.5 * (lo + hi)
    a = A - np.where(ordinary, 0.0, (1 - mid) * mu_b)
    s = S - np.where(ordinary, 0.0, (1 - mid) * mu_b)
    if sh(s) > sh(a):
        hi = mid
    else:
        lo = mid
print("break-even at kc = 1: the two-level book stops beating the gross-1 book when the burst leg earns less than %.3f of its dev gross return (%.1f bp of %.1f)" % (hi, hi * mu_b, mu_b))
print()
print("== dev itself, by third: carrier strength against the measured gain (evaluator series) ==")
after = np.r_[False, burst[:-1]] & ~burst
plain = ordinary & ~after
for i in range(3):
    sl = slice(i * 500, (i + 1) * 500)
    print("third%d: other-days mean net of the gross-1 book %+.3f bp; burst-days mean net %+.3f bp (n=%d); Sharpe of the series: gross-1 %.4f, two-level %.4f, gain %+.2f%%" % (
        i + 1, A[sl][plain[sl]].mean(), A[sl][burst[sl]].mean(), burst[sl].sum(), sh(A[sl]), sh(S[sl]), 100 * (sh(S[sl]) / sh(A[sl]) - 1)))
for i in range(6):
    sl = slice(i * 250, (i + 1) * 250)
    print("block%d (days %d-%d): other-days mean net of the gross-1 book %+.3f bp; burst days n=%d mean net %+.3f bp; mean net all days: gross-1 %+.3f bp, two-level %+.3f bp" % (
        i + 1, i * 250, i * 250 + 249, A[sl][plain[sl]].mean(), burst[sl].sum(), A[sl][burst[sl]].mean(), A[sl].mean(), S[sl].mean()))
