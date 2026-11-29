"""Break-even thresholds for adding a trend-following allocation to a 60/40 portfolio.
Inputs are published figures from Hurst, Ooi, Pedersen (JPM Fall 2017), Exhibits 1 and 7, sample
Jan 1880 - Dec 2016, simulated strategy on up to 67 futures/forward markets, 10% volatility target:
  60/40 portfolio: excess return 4.1% a year, volatility 10.7%, Sharpe 0.39 (gross of fees and costs)
  trend: excess return 11.0% gross of fee net of cost; 7.3% net of 2/20 fee and cost; volatility 9.7%
  trend 2010-2016: 6.2% gross of fee net of cost; 3.3% net of 2/20 fee and cost; volatility 8.1%
  correlation of trend with US equities: -0.01 full sample; by decade between -0.34 and 0.33
All returns are excess of cash, in % a year. No taxes. This is arithmetic on summary statistics, not a backtest.
Run:  uv run --no-project --python 3.12 python -I src/thresholds.py > thresholds.txt
"""
from math import sqrt

MU_P, VOL_P = 4.1, 10.7
VOL_T = 9.7
SR_P = MU_P / VOL_P


def mix(w, mu_t, rho, vol_t=VOL_T):
    mu = (1 - w) * MU_P + w * mu_t
    var = ((1 - w) * VOL_P) ** 2 + (w * vol_t) ** 2 + 2 * w * (1 - w) * rho * VOL_P * vol_t
    return mu, sqrt(var), mu / sqrt(var)


def breakeven(w, rho, vol_t=VOL_T):
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if mix(w, mid, rho, vol_t)[2] > SR_P:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


print("THRESHOLD ARITHMETIC (inputs: Hurst, Ooi, Pedersen 2017, Exhibits 1 and 7; 1880-2016; excess of cash; % a year)")
print("60/40: excess return %.1f, volatility %.1f, Sharpe %.3f. Trend volatility %.1f." % (MU_P, VOL_P, SR_P, VOL_T))
print()
print("Check against the paper: 80% 60/40 + 20% trend at the published net return 7.3 and correlation -0.02")
m, v, s = mix(0.2, 7.3, -0.02)
print("  computed: excess return %.2f, volatility %.2f, Sharpe %.2f   (paper Exhibit 7: 4.8, 8.7, 0.55)" % (m, v, s))
print()
print("1. Minimum net excess return of the trend allocation for the mix to have a HIGHER Sharpe than 60/40 alone")
print("   (marginal rule: mu_trend > rho x Sharpe_6040 x vol_trend; finite weights solved numerically)")
print("   %-22s %10s %10s %10s %10s" % ("corr with 60/40", "marginal", "w=10%", "w=20%", "w=30%"))
for rho in (-0.3, 0.0, 0.2, 0.3, 0.5):
    print("   rho = %5.2f            %10.2f %10.2f %10.2f %10.2f" % (
        rho, rho * SR_P * VOL_T, breakeven(0.1, rho), breakeven(0.2, rho), breakeven(0.3, rho)))
print()
print("2. Mix Sharpe at w=20%% for a grid of net trend returns and correlations (60/40 alone = %.3f)" % SR_P)
print("   %-18s %8s %8s %8s %8s" % ("net trend return", "rho=-0.3", "rho=0.0", "rho=0.3", "rho=0.5"))
for mu_t in (0.0, 1.0, 2.0, 3.3, 5.0, 7.3):
    print("   mu = %4.1f          %8.3f %8.3f %8.3f %8.3f" % tuple([mu_t] + [mix(0.2, mu_t, r)[2] for r in (-0.3, 0.0, 0.3, 0.5)]))
print()
print("3. Volatility of the mix at w=20%% (60/40 alone = %.1f): the risk reduction does not depend on the trend return" % VOL_P)
for rho in (-0.3, 0.0, 0.3, 0.5):
    print("   rho = %5.2f  volatility %.2f" % (rho, mix(0.2, 0.0, rho)[1]))
print()
print("4. All-in annual cost (fees plus costs not in the simulation) at which a stated gross return falls to the break-even, w=20%")
print("   gross = excess return gross of fee, net of simulated trading cost")
print("   %-34s %10s %10s %10s" % ("gross return", "rho=0.0", "rho=0.3", "rho=0.5"))
for lab, g in (("11.0 (1880-2016 full sample)", 11.0), ("6.2 (2010-2016)", 6.2), ("3.0 (hypothetical)", 3.0)):
    print("   %-34s %10.2f %10.2f %10.2f" % (lab, g - breakeven(0.2, 0.0), g - breakeven(0.2, 0.3), g - breakeven(0.2, 0.5)))
print()
print("5. What the published simulation took out as fees: 2/20 fee cost 11.0 - 7.3 = %.1f points a year (1880-2016)" % (11.0 - 7.3))
print("   and 6.2 - 3.3 = %.1f points a year (2010-2016). Simulated trading cost: 18.0 - 11.0 = %.1f points a year (1880-2016)," % (6.2 - 3.3, 18.0 - 11.0))
print("   7.6 - 6.2 = %.1f points a year (2010-2016)." % (7.6 - 6.2))
print()
print("6. Reading: at zero correlation the Sharpe condition is met by any net excess return above about %.2f%% a year at w=20%%;" % breakeven(0.2, 0.0))
print("   at correlation 0.3 it needs %.2f%%, at 0.5 it needs %.2f%%. The published net figures (7.3 full sample, 3.3 in 2010-2016)" % (breakeven(0.2, 0.3), breakeven(0.2, 0.5)))
print("   are above all three. The condition fails if net excess return is about zero or below while correlation is zero or above,")
print("   or if correlation with the portfolio in losses turns clearly positive. Worst-loss reduction cannot be derived from")
print("   these summary statistics; the paper reports max drawdown -62.3% for 60/40 and -50.2% for the 80/20 mix (1880-2016).")
