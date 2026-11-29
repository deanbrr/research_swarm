import math
print("CHALLENGE CHECKS, seat skeptic.challenge.C, round 1")
print("1. Harvey et al. 2019 Exhibit 5 (page 11 of the journal PDF, read from a render): average return of 3m MOM unconstrained")
print("   in the WORST S&P 500 quintile, by length of the window; windows built without reference to the drawdown periods; gross, ex post 10% vol.")
rows = [(5, -3.00, 0.30, 0.17), (22, -5.64, 1.25, 0.74), (65, -8.73, 3.73, 2.21), (261, -16.22, 14.39, 9.27)]
for d, sp, mom, allq in rows:
    print(f"   window {d:3d} days: S&P excess {sp:6.2f}%, 3m MOM {mom:5.2f}%, 3m MOM all quintiles {allq:4.2f}% | offset per unit of S&P loss {mom/abs(sp):.2f} | above its own average per unit of loss {(mom-allq)/abs(sp):.2f}")
print("   Sign is positive at every window length; the offset per unit of equity loss rises with every step in window length.")
print("   Windows overlap and the exhibit gives no standard errors.")
print("2. Seat C.1's own table (first_test.txt): mean 3m momentum return per unit of S&P loss FAST 0.34, SLOW 0.57; mean total FAST 7.7%, SLOW 23.8%.")
print("3. Break-even net excess return (marginal rule rho x Sharpe_6040 x vol_trend) as the 60/40 Sharpe ratio varies; trend vol 8.1 (2010-2016, Hurst Exhibit 1)")
for S in (0.383, 0.6, 0.8, 1.0):
    print(f"   60/40 Sharpe {S:.3f}: break-even at rho 0.3 = {0.3*S*8.1:.2f}, at rho 0.5 = {0.5*S*8.1:.2f}  (published 2010-2016 net figure: 3.3)")
print(f"   60/40 Sharpe at which 3.3 equals the break-even: rho 0.3 -> {3.3/(0.3*8.1):.2f}; rho 0.5 -> {3.3/(0.5*8.1):.2f}")
print("   The report's thresholds use the 1880-2016 Sharpe of 0.383 for a 2010-2016 return; the 60/40 Sharpe of 2010-2016 is not in the cited source.")
print("4. The one live fund (fund page figures in failure_modes.txt A6, A8): since 5 Jan 2010 fund 4.28% / T-bill 1.50% a year over 16.8 years; last 5 years fund 13.30% / T-bill 3.77%.")
n, k = 16.8, 5.0
f = math.exp((n*math.log(1.0428) - k*math.log(1.1330))/(n-k)) - 1
c = math.exp((n*math.log(1.0150) - k*math.log(1.0377))/(n-k)) - 1
print(f"   implied first {n-k:.1f} years (Jan 2010 to about Oct 2021): fund {100*f:.2f}% a year, T-bill {100*c:.2f}% a year, excess {100*(f-c):.2f} points a year")
print("   against the 20%-weight break-even of 0.42 at correlation 0.0: the fund's first 11.8 years did not clear it; the 2.78 since inception comes from the last five years.")
print("5. Hurst et al. 2017 Exhibit 8 ranks drawdowns by depth, not length, and its rank-7 entry (peak Mar 2015, trough May 2016) has recovery N/A at Dec 2016:")
print("   21 months unrecovered when the sample ends, so 54 months is the longest completed stretch among the ten deepest, not a maximum.")
