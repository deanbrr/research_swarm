"""First test, seat C.1: does the trend-following return in an equity / 60-40 drawdown sort by the
speed of the drawdown?  Rules R1-R5 were fixed in NOTEBOOK.md before the data were collected.

Data are transcribed by eye from rendered pages of the two primary papers (see header printed below).
Run:  uv run --no-project --python 3.12 python -I src/first_test.py > first_test.txt
"""
from datetime import date

# ---------------------------------------------------------------------------------------------
# SAMPLE H: Harvey, Hoyle, Rattray, Sargaison, Taylor, van Hemert, "The Best of Strategies for the
# Worst of Times: Can Portfolios Be Crisis Proofed?", Journal of Portfolio Management, July 2019,
# Exhibit 2 (page 4). Eight periods in which the S&P 500 lost more than 15% from its peak, daily
# data 1985-2018. Momentum = time-series momentum on 50 futures and forwards, each strategy scaled
# ex post to 10% annualised volatility; "unconstrained" rows. GROSS of transaction costs and fees.
# Bonds = long 10-year Treasury futures, excess return.
# (name, peak, trough, weekdays, S&P500 funded %, bonds excess %, mom 1m %, mom 3m %, mom 12m %)
H = [
    ("Black Monday 1987",     date(1987, 8, 25), date(1987, 10, 19),  39, -32.9, -8.3,  5.6, 10.3,  0.4),
    ("Gulf War 1990",         date(1990, 7, 16), date(1990, 10, 11),  63, -19.2, -2.7, 19.3, 10.5, 12.2),
    ("Asian Crisis 1998",     date(1998, 7, 17), date(1998, 8, 31),   31, -19.2,  3.0,  9.0,  9.3,  7.7),
    ("Tech Burst 2000-02",    date(2000, 9, 1),  date(2002, 10, 9),  548, -47.4, 24.2, 31.3, 50.7, 52.3),
    ("Financial Crisis 07-09", date(2007, 10, 9), date(2009, 3, 9),  369, -55.2, 20.4, 28.6, 32.6, 17.3),
    ("Euro Crisis I 2010",    date(2010, 4, 23), date(2010, 7, 2),    50, -15.6,  5.7,  2.7,  0.5, -4.0),
    ("Euro Crisis II 2011",   date(2011, 4, 29), date(2011, 10, 3),  111, -18.6, 10.1,  4.9, 10.9, -4.1),
    ("2018Q4",                date(2018, 9, 20), date(2018, 12, 24),  67, -19.4,  2.5,  8.1,  0.8, -2.8),
]

# SAMPLE A: Hurst, Ooi, Pedersen, "A Century of Evidence on Trend-Following Investing", Journal of
# Portfolio Management, Fall 2017, Exhibit 6 (bar chart): the 10 largest drawdowns of a 60% US
# stocks / 40% US bonds portfolio, 1880-2016, monthly data. Trend = equal blend of 1-, 3-, 12-month
# time-series momentum on up to 67 markets, 10% target volatility, GROSS of fee, NET of simulated cost.
# The exhibit is a chart: start and end months and the SIGN of each bar are read exactly; magnitudes
# are eyeball readings (marked approx) and are NOT used in the test.
# (name, start (y,m), end (y,m), sign of trend return, approx trend %, approx 60/40 %)
A = [
    ("Panic of 1893",        (1893, 2), (1893, 8),  +1,  10, -17),
    ("Panic of 1907",        (1906, 10), (1907, 12), +1,  30, -18),
    ("WW1",                  (1916, 12), (1917, 12), +1,  35, -14),
    ("Great Depression",     (1929, 9), (1932, 6),  +1,  53, -62),
    ("1937 Recession",       (1937, 3), (1938, 3),  -1,  -7, -33),
    ("Stagflation",          (1968, 12), (1970, 6), +1,  73, -20),
    ("Oil Crisis",           (1973, 1), (1974, 9),  +1, 128, -31),
    ("1987 Crash",           (1987, 9), (1987, 11), -1,  -3, -18),
    ("End of Dot-Com Bubble", (2000, 9), (2002, 9), +1,  38, -22),
    ("Financial Crisis",     (2007, 11), (2009, 2), +1,  31, -31),
]


def cal_months_le3(p, t):
    """R1: FAST if trough is no later than 3 calendar months after the peak."""
    y, m = p.year, p.month + 3
    if m > 12:
        y, m = y + 1, m - 12
    lim = date(y, m, min(p.day, 28))
    return t <= lim


def share(xs):
    return sum(1 for x in xs if x > 0), len(xs)


def mean(xs):
    return sum(xs) / len(xs)


def verdict(pf, nf, ps, ns, mf, ms):
    sf, ss = pf / nf, ps / ns
    a = (ss - sf) >= 0.20 - 1e-9
    b = ms > mf
    return "PASS" if (a and b) else "FAIL", sf, ss


print("FIRST TEST (rules R1-R3 fixed in NOTEBOOK.md before data collection)")
print("R1: FAST = peak to trough within 3 calendar months; SLOW = longer.")
print("R2: trend helped = trend return over the same dates > 0.")
print("R3: PASS only if share(trend>0 | SLOW) - share(trend>0 | FAST) >= 20 points AND mean(SLOW) > mean(FAST).")
print()
print("SAMPLE H: Harvey et al. 2019 Exhibit 2; S&P 500 drawdowns > 15%, daily data 1985-2018 (published July 2019).")
print("Momentum on 50 futures/forwards, scaled to 10% vol, GROSS of transaction costs and fees. Total returns in %.")
print("%-24s %-10s %-10s %5s %-5s %7s %7s %7s %7s %7s %7s" % (
    "episode", "peak", "trough", "wkdys", "speed", "SP500", "bonds", "mom1m", "mom3m", "mom12m", "blend"))
rows = []
for n, p, t, d, sp, b, m1, m3, m12 in H:
    sp_ = "FAST" if cal_months_le3(p, t) else "SLOW"
    blend = (m1 + m3 + m12) / 3.0
    rows.append((n, sp_, d, sp, b, m1, m3, m12, blend))
    print("%-24s %-10s %-10s %5d %-5s %7.1f %7.1f %7.1f %7.1f %7.1f %7.1f" % (
        n, p.isoformat(), t.isoformat(), d, sp_, sp, b, m1, m3, m12, blend))
print("(blend = simple average of the 1m, 3m and 12m rows; my construction, not a row of the exhibit)")
print()


def run(rows, label):
    print("Result, sample H, %s:" % label)
    for name, idx in (("mom1m", 5), ("mom3m", 6), ("mom12m", 7), ("blend", 8)):
        f = [r[idx] for r in rows if r[1] == "FAST"]
        s = [r[idx] for r in rows if r[1] == "SLOW"]
        pf, nf = share(f)
        ps, ns = share(s)
        v, sf, ss = verdict(pf, nf, ps, ns, mean(f), mean(s))
        print("  H %-6s FAST positive %d of %d, mean %5.1f%% | SLOW positive %d of %d, mean %5.1f%% | R3 %s" % (
            name, pf, nf, mean(f), ps, ns, mean(s), v))


run(rows, "R1 as fixed (2018Q4 = 3 months and 4 days = SLOW)")
alt = [(r[0], "FAST" if r[0] == "2018Q4" else r[1]) + r[2:] for r in rows]
run(alt, "sensitivity: 2018Q4 (67 weekdays) counted as FAST")
print()
print("Return per unit of time and per unit of equity loss (sample H, as fixed):")
print("%-24s %-5s %9s %9s %9s %9s" % ("episode", "speed", "3m/yr", "12m/yr", "3m/|SP|", "12m/|SP|"))
for n, sp_, d, sp, b, m1, m3, m12, blend in rows:
    print("%-24s %-5s %9.1f %9.1f %9.2f %9.2f" % (n, sp_, m3 * 261.0 / d, m12 * 261.0 / d, m3 / -sp, m12 / -sp))
for lab, idx in (("3m", 6), ("12m", 7)):
    f = [r[idx] * 261.0 / r[2] for r in rows if r[1] == "FAST"]
    s = [r[idx] * 261.0 / r[2] for r in rows if r[1] == "SLOW"]
    print("  mean simple-annualised %s momentum return: FAST %5.1f%% per year, SLOW %5.1f%% per year" % (lab, mean(f), mean(s)))
    f = [r[idx] / -r[3] for r in rows if r[1] == "FAST"]
    s = [r[idx] / -r[3] for r in rows if r[1] == "SLOW"]
    print("  mean %s momentum return per unit of S&P loss: FAST %5.2f, SLOW %5.2f" % (lab, mean(f), mean(s)))
print("  (annualised = total return x 261 / weekdays, no compounding)")
print()
print("Bond split (R4), sample H:")
for lab, cond in (("bonds fell too (bond excess return < 0)", lambda b: b < 0), ("bonds offset (bond excess return > 0)", lambda b: b > 0)):
    sel = [r for r in rows if cond(r[4])]
    print("  %-40s n=%d: mom1m positive %d, mom3m positive %d, mom12m positive %d; mean mom3m %5.1f%%, mean bonds %5.1f%%" % (
        lab, len(sel), share([r[5] for r in sel])[0], share([r[6] for r in sel])[0], share([r[7] for r in sel])[0],
        mean([r[6] for r in sel]), mean([r[4] for r in sel])))
print("  episodes with bonds < 0: " + ", ".join(r[0] for r in rows if r[4] < 0))
print()
print("SAMPLE A: Hurst, Ooi, Pedersen 2017 Exhibit 6; 10 largest 60/40 drawdowns, monthly data 1880-2016 (published Fall 2017).")
print("Trend = blend of 1/3/12-month signals, 10% vol target, GROSS of fee, NET of simulated cost. Signs exact, magnitudes approx (chart).")
print("%-24s %-8s %-8s %6s %-5s %5s %10s %10s" % ("episode", "start", "end", "months", "speed", "sign", "trend~%", "60/40~%"))
arows = []
for n, s, e, sg, tr, pf in A:
    months = (e[0] - s[0]) * 12 + (e[1] - s[1])
    sp_ = "FAST" if months <= 3 else "SLOW"
    arows.append((n, sp_, months, sg))
    print("%-24s %04d-%02d  %04d-%02d  %6d %-5s %5s %10d %10d" % (n, s[0], s[1], e[0], e[1], months, sp_, "+" if sg > 0 else "-", tr, pf))
f = [r[3] for r in arows if r[1] == "FAST"]
s = [r[3] for r in arows if r[1] == "SLOW"]
print("Result, sample A: FAST positive %d of %d | SLOW positive %d of %d | mean length %.1f months" % (
    share(f)[0], len(f), share(s)[0], len(s), mean([r[2] for r in arows])))
print("  sample A has %d FAST episode(s): the share among FAST rests on one observation, so R3 cannot be judged on it." % len(f))
print()
print("Same episode, two sources: 1987. Sample H (daily, Aug 25 - Oct 19 1987): mom1m +5.6, mom3m +10.3, mom12m +0.4 (all > 0).")
print("  Sample A (monthly, Sep 1987 - Nov 1987): trend sign negative. The sign of the one FAST episode in sample A depends on source and dates.")
print()
print("AFTER BOTH PAPERS (index of live funds, net of fees; windows are calendar months or years, NOT the peak-to-trough dates):")
print("  2020 (equity fall Feb-Mar 2020, about 1 month, FAST): SG Trend Index March 2020 +1.82%, year to date end-March +2.29% (Hedgeweek, 6 Apr 2020).")
print("  2022 (equity and bond fall through 2022, about 9 months, SLOW, bonds fell too): SG Trend Index calendar 2022 +27.35% (Hedgeweek, 10 Jan 2023).")
print("  2024-25 (includes the fast equity fall of spring 2025): SG Trend Index -20.4% from May 2024 through May 2025 (Cambridge Associates, 19 Aug 2025).")
print("  count by sign: FAST 1 positive (2020), 1 negative (2025, window not matched); SLOW 1 positive (2022). Too few to test.")
print()
print("VERDICT ON THE FIRST TEST")
print("  Sample H is the only sample with more than one FAST episode (4 FAST, 4 SLOW).")
print("  In it R3 fails for mom1m, mom3m and mom12m (hit rates equal, or higher in FAST); it passes only for my own blend,")
print("  by one episode whose blend return is -0.3% (Euro Crisis I). With 2018Q4 moved to FAST nothing passes.")
print("  Sample A fits the story in sign (8 of 9 SLOW positive, 0 of 1 FAST) but has one FAST episode, and sample H gives that episode the opposite sign.")
print("  The pre-fixed speed rule is NOT SUPPORTED: positive trend return in a drawdown does not sort on fast vs slow at 3 months.")
print("  What does differ: SIZE. The two drawdowns longer than a year (2000-02, 2007-09) carry mean mom12m of %.1f%%; the other six carry %.1f%%." % (
    mean([r[7] for r in rows if r[2] > 261]), mean([r[7] for r in rows if r[2] <= 261])))
print("  That observation was made after seeing the data (2 episodes) and is a conjecture, not a result.")
