"""Seat B.1, stage r1e2: what does the formula of conjecture M000010 predict for the group's MERGED
forecast (EMA2 of f03 + EMA2.75 of f07*f10 as carrier, f05 on burst days, no f01)?

Written and run BEFORE any sized arm of the merged forecast is evaluated or simulated. Input: the
PRIVATE replica series of arm A only (gross 1 every day), from emulate.py. Every number printed
here is a private replica figure on the public dev file: a prediction to compare the evaluator
with, NOT an evaluator score.

Two formulas, both applied to arm A's own daily series:
  F0  the conjecture's two-state formula as used in stage r1e1: ordinary days scaled by g, burst
      days kept (it scales the cost of the trip in and out of a burst book with g, which stage
      r1e1 showed to be wrong: M000033).
  F1  the same with the trip cost put in. Per day type, for ordinary gross g:
        plain ordinary day (yesterday ordinary):  g * net_A[t]                      (exact)
        burst day:                                gross_A[t] - c * T_A[t] * phi(g, rho_in)
        ordinary day after a burst day:           g * gross_A[t] - c * T_A[t] * phi(g, rho_out)
      phi(g, rho) = sqrt(1 + g^2 - 2 g rho) / sqrt(2 - 2 rho): the turnover between a unit book and
      an unrelated book of gross g, relative to g = 1; rho is pinned by arm A's own mean turnover
      on that kind of day, mean T_A = sqrt(2 - 2 rho) (so phi(0) * mean T_A = 1: leaving a unit
      book for nothing costs 1). Nothing in F1 is fitted to a sized arm of this forecast.

usage: uv run --with numpy python predict2.py <armA replica .npz> <label> [f03|merged]
"""
import sys

import numpy as np

DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
ANN = np.sqrt(252.0)
C_BP = 10.0

d = np.load(DATA)
X = d["features"].astype(np.float64)
T = X.shape[0]
s5 = X[:, :, 5].std(axis=1)
burst = s5 > 3.0
prev_burst = np.r_[False, burst[:-1]]
after = prev_burst & ~burst            # ordinary day that follows a burst day (pays the way out)
ordinary = ~burst
plain = ordinary & ~after
burst_in = burst & ~prev_burst         # burst day entered from an ordinary book
burst_bb = burst & prev_burst          # burst day that follows a burst day

a = np.load(sys.argv[1])
label = sys.argv[2]
kind = sys.argv[3] if len(sys.argv) > 3 else "merged"
net = 1e4 * a["net"]            # bp
gr = 1e4 * a["gross_ret"]
cost = 1e4 * a["cost"]
turn = a["turn"]
gex = a["gex"]


def sh(x):
    return x.mean() / x.std(ddof=1) * ANN


print("### PRIVATE REPLICA of arm A (gross 1 daily) of forecast '%s' on the public dev file. NOT evaluator scores. ###" % label)
print("days: total=%d burst=%d (entered from an ordinary book: %d, after another burst day: %d) after_burst_ordinary=%d plain_ordinary=%d" % (
    T, burst.sum(), burst_in.sum(), burst_bb.sum(), after.sum(), plain.sum()))
print("arm A replica: gross exposure min=%.4f max=%.4f; replica net Sharpe of arm A = %.4f (ddof 1)" % (gex.min(), gex.max(), sh(net)))
for nm, m in (("burst", burst), ("ordinary(all)", ordinary), ("ordinary:plain", plain), ("ordinary:after_burst", after)):
    print("%-22s n=%4d gross_ret_bp mean=%+8.3f sd=%7.3f | cost_bp mean=%6.3f turnover mean=%.4f | net_bp mean=%+8.3f sd=%7.3f" % (
        nm, m.sum(), gr[m].mean(), gr[m].std(), cost[m].mean(), turn[m].mean(), net[m].mean(), net[m].std()))

m_o, v_o = net[ordinary].mean(), net[ordinary].var()
m_b, v_b = net[burst].mean(), net[burst].var()
k_o = m_o / (v_o + m_o ** 2)
k_b = m_b / (v_b + m_b ** 2)
print()
print("formula inputs, net of costs, per unit of gross (bp, bp^2):")
print("m_ordinary=%+.4f v_ordinary=%.2f s2_ordinary=m^2/v=%.5f" % (m_o, v_o, m_o ** 2 / v_o))
print("m_burst=%+.4f v_burst=%.2f s2_burst=m^2/v=%.5f" % (m_b, v_b, m_b ** 2 / v_b))
print("m/(v+m^2): ordinary=%.6f burst=%.6f" % (k_o, k_b))
print("F0 formula_ratio_burst_to_ordinary_gross=%.3f  => with burst days at the cap (gross 1) F0 asks for ordinary gross g*=%.4f" % (k_b / k_o, k_o / k_b))

t_in = turn[burst_in].mean()
t_out = turn[after].mean()
rho_in = 1.0 - t_in ** 2 / 2.0
rho_out = 1.0 - t_out ** 2 / 2.0
print("trip model of F1: arm A mean turnover on a burst day entered from an ordinary book=%.4f => rho_in=%.4f; on the day after=%.4f => rho_out=%.4f" % (
    t_in, rho_in, t_out, rho_out))


def phi(g, rho):
    return np.sqrt(1.0 + g * g - 2.0 * g * rho) / np.sqrt(2.0 - 2.0 * rho)


def f0(g):
    return np.where(ordinary, g * net, net)


def f1(g):
    x = g * net                                         # plain ordinary days: exact
    x = np.where(burst_bb, net, x)                      # burst after burst: unchanged
    x = np.where(burst_in, gr - C_BP * turn * phi(g, rho_in), x)
    x = np.where(after, g * gr - C_BP * turn * phi(g, rho_out), x)
    return x


grid = [1.0, 0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]
s_a = sh(net)
print()
print("predicted net Sharpe and relative gain over arm A (gross 1 daily) by ordinary gross g, burst days at gross 1:")
print("g      F0_sharpe  F0_gain    F1_sharpe  F1_gain    F1_net_bp(plain/after/burst)")
for g in grid:
    x0, x1 = f0(g), f1(g)
    print("%.2f   %.4f     %+6.2f%%    %.4f     %+6.2f%%    %+.2f/%+.2f/%+.2f" % (
        g, sh(x0), 100 * (sh(x0) / s_a - 1), sh(x1), 100 * (sh(x1) / s_a - 1), x1[plain].mean(), x1[after].mean(), x1[burst].mean()))
fine = np.round(np.arange(0.02, 1.0001, 0.01), 2)
s0 = np.array([sh(f0(g)) for g in fine])
s1 = np.array([sh(f1(g)) for g in fine])
print("F0 optimum: g*=%.2f gain=%+.2f%%   F1 optimum: g*=%.2f gain=%+.2f%%" % (
    fine[s0.argmax()], 100 * (s0.max() / s_a - 1), fine[s1.argmax()], 100 * (s1.max() / s_a - 1)))
x07 = f1(0.7)
print("PREDICTION_F1_gain_two_level(0.7)_over_A = %+.2f%%   (F0: %+.2f%%)" % (100 * (sh(x07) / s_a - 1), 100 * (sh(f0(0.7)) / s_a - 1)))
print("F1 by third of the period, g=0.7 against g=1: " + " ".join(
    "days%d-%d:%+.2f%%" % (i, i + 499, 100 * (sh(x07[i:i + 500]) / sh(net[i:i + 500]) - 1)) for i in (0, 500, 1000)))
x06 = f1(0.6)
print("F1 by third of the period, g=0.6 against g=1: " + " ".join(
    "days%d-%d:%+.2f%%" % (i, i + 499, 100 * (sh(x06[i:i + 500]) / sh(net[i:i + 500]) - 1)) for i in (0, 500, 1000)))
print("F1 predicted difference of Sharpe points, two-level(g) minus arm A: " + " ".join("g=%.2f:%+.4f" % (g, sh(f1(g)) - s_a) for g in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)))

# the dispersion of the carrier, which the fixed-K arm sizes by and the two-level arm does not (features only)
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
slow = 5.1 * e3 if kind == "f03" else 5.1 * e3 + 5.8 * ep
disp = np.abs(slow).sum(1)
dd = disp[ordinary] / disp[ordinary].mean()
conc = (slow ** 2).sum(1) / disp ** 2 * slow.shape[1]     # 40 * sum w^2 for the unit-gross book: 1 = equal weights
print()
print("carrier '%s' (features only, no returns):" % kind)
print("cross-sectional sd of the slow forecast, mean over days: %.3f bp; of its legs: f03 leg %.3f bp, f07*f10 leg %.3f bp" % (
    slow.std(1).mean(), (5.1 * e3).std(1).mean(), (5.8 * ep).std(1).mean()))
print("dispersion sum|slow| on ordinary days: mean=%.3f bp cv=%.4f min/mean=%.3f max/mean=%.3f p01/mean=%.3f p05/mean=%.3f" % (
    disp[ordinary].mean(), dd.std(), dd.min(), dd.max(), np.quantile(dd, 0.01), np.quantile(dd, 0.05)))
print("concentration 40*sum(w^2) of the unit-gross carrier book on ordinary days: mean=%.3f cv=%.4f" % (conc[ordinary].mean(), conc[ordinary].std() / conc[ordinary].mean()))
print("fixed-K book: gross on an ordinary day = g * sum|slow| / mean; implied active_fraction over all days (burst days at the cap): " + " ".join(
    "g=%.2f:%.4f" % (g, ((g * dd >= 0.5).sum() + burst.sum()) / T) for g in (0.9, 0.8, 0.7, 0.65, 0.6, 0.55, 0.5)))
print("if expected return per unit gross is proportional to dispersion, sizing by dispersion multiplies the ordinary-day Sharpe by sqrt(1+cv^2) = %.4f" % np.sqrt(1 + dd.std() ** 2))
