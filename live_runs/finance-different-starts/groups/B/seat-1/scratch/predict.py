"""Seat B.1: what does the formula of conjecture M000010, g_t proportional to m_t / (v_t + m_t^2),
predict for THIS forecast (EMA2 of f03 as carrier, f05 on burst days, no f01)?

Written and run BEFORE either arm is evaluated. Input: the PRIVATE replica series of arm A only
(gross 1 every day), from emulate.py. Every number printed here is a private replica figure on the
public dev file: a prediction to compare the evaluator with, NOT an evaluator score.

usage: uv run --with numpy python predict.py <armA replica .npz>
"""
import sys

import numpy as np

DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
ANN = np.sqrt(252.0)

d = np.load(DATA)
X = d["features"].astype(np.float64)
T = X.shape[0]
s5 = X[:, :, 5].std(axis=1)
burst = s5 > 3.0
after = np.r_[False, burst[:-1]] & ~burst          # ordinary day that follows a burst day (pays the way out)
ordinary = ~burst
plain = ordinary & ~after

a = np.load(sys.argv[1])
net = 1e4 * a["net"]            # bp
gr = 1e4 * a["gross_ret"]
cost = 1e4 * a["cost"]
turn = a["turn"]
gex = a["gex"]

print("### PRIVATE REPLICA of arm A (gross 1 daily) on the public dev file. NOT evaluator scores. ###")
print("### Purpose: the prediction of M000010's formula for this forecast, written before any evaluation. ###")
print("days: total=%d burst=%d after_burst_ordinary=%d plain_ordinary=%d" % (T, burst.sum(), after.sum(), plain.sum()))
print("arm A replica: gross exposure min=%.4f max=%.4f (unit gross on every day, so every figure below is per unit of gross)" % (gex.min(), gex.max()))
for nm, m in (("burst", burst), ("ordinary(all)", ordinary), ("ordinary:plain", plain), ("ordinary:after_burst", after)):
    print("%-22s n=%4d gross_ret_bp mean=%+8.3f sd=%7.3f | cost_bp mean=%6.3f turnover mean=%.4f | net_bp mean=%+8.3f sd=%7.3f" % (
        nm, m.sum(), gr[m].mean(), gr[m].std(), cost[m].mean(), turn[m].mean(), net[m].mean(), net[m].std()))

p_b = burst.mean()
p_o = ordinary.mean()
m_o, v_o = net[ordinary].mean(), net[ordinary].var()
m_b, v_b = net[burst].mean(), net[burst].var()
k_o = m_o / (v_o + m_o ** 2)
k_b = m_b / (v_b + m_b ** 2)
print()
print("formula inputs, net of costs, per unit of gross (bp, bp^2):")
print("m_ordinary=%+.4f v_ordinary=%.2f s2_ordinary=m^2/v=%.5f" % (m_o, v_o, m_o ** 2 / v_o))
print("m_burst=%+.4f v_burst=%.2f s2_burst=m^2/v=%.5f" % (m_b, v_b, m_b ** 2 / v_b))
print("m/(v+m^2): ordinary=%.6f burst=%.6f" % (k_o, k_b))
print("formula_ratio_burst_to_ordinary_gross=%.3f  => with burst days at the cap (gross 1) the formula asks for ordinary gross g*=%.4f" % (k_b / k_o, k_o / k_b))


def mix(g):
    """Sharpe of: arm A's ordinary days scaled by g, its burst days kept at gross 1 (two-state formula)."""
    x = np.where(ordinary, g * net, net)
    return x.mean() / x.std() * ANN, x


s1, _ = mix(1.0)
print()
print("two-state formula prediction (arm A's own daily series, ordinary days scaled by g, burst days at 1):")
print("ordinary_gross  predicted_net_sharpe  predicted_relative_gain_over_gross_1")
for g in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, k_o / k_b, 0.1, 0.05):
    s, _ = mix(g)
    print("g=%.4f  sharpe=%.4f  gain=%+.2f%%" % (g, s, 100 * (s / s1 - 1)))
s07, x07 = mix(0.7)
print("PREDICTION_formula_gain_B(0.7)_over_A = %+.2f%%" % (100 * (s07 / s1 - 1)))
print("by third of the period (formula, g=0.7 against g=1): " + " ".join(
    "days%d-%d:%+.2f%%" % (i, i + 499, 100 * ((x07[i:i + 500].mean() / x07[i:i + 500].std()) / (net[i:i + 500].mean() / net[i:i + 500].std()) - 1))
    for i in (0, 500, 1000)))

# what the two-state formula leaves out
F_abs = np.abs(5.1 * 1.0 * 0 + 0)  # placeholder to keep the section self-describing
x3 = X[:, :, 3] - X[:, :, 3].mean(1, keepdims=True)
al = 1 - 0.5 ** (1 / 2.0)
ema = np.empty_like(x3)
ema[0] = x3[0]
for t in range(1, T):
    ema[t] = ema[t - 1] + al * (x3[t] - ema[t - 1])
disp = np.abs(5.1 * ema).sum(1)
dd = disp[ordinary] / disp[ordinary].mean()
print()
print("left out of the two-state formula (stated so that the comparison is fair):")
print("(i) carrier dispersion sum|F| on ordinary days: mean=%.3f bp cv=%.4f min/mean=%.3f max/mean=%.3f p01/mean=%.3f p05/mean=%.3f" % (
    disp[ordinary].mean(), dd.std(), dd.min(), dd.max(), np.quantile(dd, 0.01), np.quantile(dd, 0.05)))
print("    fixed-K book: gross on ordinary day = g * sum|F|/mean; share of ordinary days with gross >= 0.5: " + " ".join(
    "g=%.2f:%.4f" % (g, (g * dd >= 0.5).mean()) for g in (0.9, 0.8, 0.7, 0.65, 0.6, 0.55, 0.5)))
print("    implied active_fraction over all days (burst days at the cap): " + " ".join(
    "g=%.2f:%.4f" % (g, ((g * dd >= 0.5).sum() + burst.sum()) / T) for g in (0.9, 0.8, 0.7, 0.65, 0.6, 0.55, 0.5)))
print("    if expected return per unit gross is proportional to dispersion, sizing by dispersion multiplies the ordinary-day gross mean return by 1+cv^2 = %.4f" % (1 + dd.std() ** 2))
print("    correlation over ordinary days between dispersion and arm A's gross return: %+.4f (se about %.4f)" % (
    np.corrcoef(dd, gr[ordinary])[0, 1], 1 / np.sqrt(ordinary.sum())))
print("(ii) trips in and out of the burst book are not proportional to ordinary gross: arm A turnover on burst days mean=%.4f, on the day after=%.4f, on plain ordinary days=%.4f" % (
    turn[burst].mean(), turn[after].mean(), turn[plain].mean()))
print("     for unrelated books the trip is about sqrt(1+g^2) per leg: g=1: %.3f, g=0.7: %.3f, g=0.5: %.3f" % (np.sqrt(2), np.sqrt(1.49), np.sqrt(1.25)))
