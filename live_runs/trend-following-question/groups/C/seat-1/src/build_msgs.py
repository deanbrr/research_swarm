"""Build blackboard messages whose quotes are copied from the artifacts by prefix match (so they are verbatim)."""
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = "groups/C/seat-1/"
HARVEY = "https://people.duke.edu/~charvey/Research/Published_Papers/P140_The_best_of.pdf"
HURST = "https://fairmodel.econ.yale.edu/ec439/hurst.pdf"
RUNCMD = "uv run --no-project --python 3.12 python -I groups/C/seat-1/src/%s > groups/C/seat-1/%s"


def line(fname, startswith, cut=None):
    for ln in open(os.path.join(HERE, fname), encoding="utf-8"):
        s = ln.strip()
        if s.startswith(startswith):
            if cut:
                s = s[: s.index(cut) + len(cut)]
            assert 6 <= len(s) <= 300, (len(s), s)
            return s
    raise SystemExit("no line starts with: " + startswith)


msgs = {}

msgs["m3"] = {
    "kind": "dead_end", "author": "C.1", "round": 1,
    "subtask": "Does the trend-following return during an equity or 60/40 drawdown depend on how fast the drawdown unfolds (fast = peak to trough within 3 months)?",
    "result": (
        "Not supported under the rule fixed before the data were collected (fast = trough within 3 calendar months of the peak; "
        "pass = share of episodes with trend return > 0 at least 20 points higher among slow episodes, and a higher mean). "
        "Sample H, Harvey et al. 2019 Exhibit 2: eight S&P 500 drawdowns > 15%, daily data 1985-2018, momentum on 50 futures scaled to 10% vol, "
        "GROSS of costs and fees; 4 fast, 4 slow. Positive in fast / slow: 1-month momentum 4 of 4 / 4 of 4; 3-month 4 of 4 / 4 of 4; "
        "12-month 3 of 4 / 2 of 4. The rule fails for all three published signals. It passes only for a blend I constructed (3 of 4 / 4 of 4), "
        "by one episode with a blend return of -0.3%. Mean total return is higher in slow episodes (3-month: 23.8% vs 7.7%) because they last longer: "
        "per year of drawdown the 3-month signal earned 48.3% in fast and 19.0% in slow episodes; per unit of S&P loss 0.34 and 0.57. "
        "Sample A, Hurst et al. 2017 Exhibit 6: ten largest 60/40 drawdowns, monthly 1880-2016, gross of fee net of cost: slow 8 of 9 positive, fast 0 of 1. "
        "It fits in sign but has one fast episode (1987), and sample H gives 1987 the opposite sign for all three signals (different dates and data frequency). "
        "After both papers, live-fund index net of fees, calendar windows not matched to the drawdown dates: fast 2020 positive (SG Trend +1.82% in March 2020), "
        "slow 2022 positive (+27.35% in 2022), and -20.4% from May 2024 through May 2025, a period containing a fast equity fall. "
        "Red-team count: the sample that matches the story (A) cannot test it; the independent sample that can (H) does not show it. "
        "Limits: 8 and 10 episodes, three shared between samples; sample H is gross of costs; Exhibit 6 magnitudes are chart readings and were not used. "
        "Seen after the fact, untested: the two drawdowns longer than a year carry mean 12-month momentum of 34.8%, the other six 1.6%."
    ),
    "rationale": "M000004 supplies sample H (dates, lengths, momentum and bond returns); M000005 supplies sample A and the authors' statement of the speed mechanism. Rules are in groups/C/seat-1/NOTEBOOK.md, written before the papers were opened; table and counts in first_test.txt.",
    "refs": ["M000004", "M000005", HARVEY, HURST,
             "https://www.hedgeweek.com/ctas-enjoy-solid-gains-during-torrid-month-markets/",
             "https://www.hedgeweek.com/flat-december-sees-ctas-complete-record-year-2022/",
             "https://publishedresearch.cambridgeassociates.com/?p=19140"],
    "evidence": {
        "artifact": REL + "first_test.txt", "command": RUNCMD % ("first_test.py", "first_test.txt"),
        "quotes": [
            line("first_test.txt", "H mom1m  FAST positive 4 of 4", "R3 FAIL"),
            line("first_test.txt", "H mom3m  FAST positive 4 of 4", "R3 FAIL"),
            line("first_test.txt", "H mom12m FAST positive 3 of 4", "R3 FAIL"),
            line("first_test.txt", "H blend  FAST positive 3 of 4", "R3 PASS"),
            line("first_test.txt", "mean simple-annualised 3m momentum return"),
            line("first_test.txt", "Result, sample A: FAST positive 0 of 1", "SLOW positive 8 of 9"),
            line("first_test.txt", "The pre-fixed speed rule is NOT SUPPORTED"),
            line("first_test.txt", "What does differ: SIZE."),
        ]},
    "tags": ["trend-following", "drawdown-speed", "crisis-alpha", "pre-registered", "red-team"],
}

msgs["m4"] = {
    "kind": "fact", "author": "C.1", "round": 1,
    "subtask": "What net return does a trend-following allocation need, given its correlation with a 60/40 portfolio, to raise the portfolio's Sharpe ratio, and at what all-in cost does a stated gross return fall below that?",
    "result": (
        "Arithmetic on published summary statistics (Hurst, Ooi, Pedersen 2017, Exhibits 1 and 7; simulation Jan 1880 - Dec 2016; returns in excess of cash; "
        "60/40 gross of fees: 4.1% a year, volatility 10.7%; trend volatility 9.7%). The script reproduces the paper's 80/20 mix "
        "(computed Sharpe 0.54 against the published 0.55). Break-even net excess return of the trend allocation for the mix to beat the 60/40 Sharpe, "
        "at a 20% weight: 0.42% a year at correlation 0.0, 1.47% at 0.3, 2.14% at 0.5, -0.71% at -0.3 (marginal rule: correlation x 60/40 Sharpe x trend volatility). "
        "The published net-of-2/20 figures, 7.3% (1880-2016) and 3.3% (2010-2016), are above each of these. "
        "All-in annual cost that brings a gross-of-fee, net-of-simulated-trading-cost return down to break-even at a 20% weight: from 6.2% (2010-2016) the room is "
        "5.78 points at correlation 0.0, 4.73 at 0.3, 4.06 at 0.5; from a hypothetical 3.0% it is 2.58, 1.53 and 0.86 points. "
        "The 2/20 fee in the simulation took 3.7 points a year over 1880-2016 and 2.9 points over 2010-2016. "
        "Volatility of the mix at a 20% weight is 8.78 at correlation 0.0 and 9.68 at 0.5 against 10.7 for 60/40 alone, whatever the trend return. "
        "Not derivable from summary statistics: the worst-loss condition (the paper reports max drawdown -62.3% for 60/40 and -50.2% for the mix). "
        "Limits: one simulated history, 60/40 statistics gross of fees, constant correlation assumed, no taxes; a mean-variance condition says nothing about "
        "the correlation that applies inside drawdowns."
    ),
    "rationale": "Inputs are the figures quoted in M000005. Computed by src/thresholds.py; output in thresholds.txt.",
    "refs": ["M000005", HURST],
    "evidence": {
        "artifact": REL + "thresholds.txt", "command": RUNCMD % ("thresholds.py", "thresholds.txt"),
        "quotes": [
            line("thresholds.txt", "computed: excess return 4.74"),
            line("thresholds.txt", "rho =  0.00                  0.00"),
            line("thresholds.txt", "rho =  0.30                  1.12"),
            line("thresholds.txt", "rho =  0.50                  1.86"),
            line("thresholds.txt", "6.2 (2010-2016)"),
            line("thresholds.txt", "3.0 (hypothetical)"),
            line("thresholds.txt", "5. What the published simulation took out as fees", "(1880-2016)"),
        ]},
    "tags": ["trend-following", "break-even", "fees", "correlation", "sharpe"],
}

msgs["m5"] = {
    "kind": "fact", "author": "C.1", "round": 1,
    "subtask": "How large are the ways a trend-following allocation disappoints that public documents can price: fees and costs, long losing stretches, dispersion between managers, bonds hedging or failing to hedge?",
    "result": (
        "Transcribed from public sources, each with period and fee basis (full list in failure_modes.txt). "
        "FEES: in the 1880-2016 simulation a hypothetical 2/20 fee took 3.7 points a year (11.0% to 7.3% excess return) and 2.9 points in 2010-2016 (6.2% to 3.3%); "
        "futures roll costs are outside the simulation. One publicly offered US managed-futures mutual fund (Class I; shown as a vehicle, not as the class) lists a "
        "1.05% management fee and a 1.25% adjusted expense ratio (3.09% gross including 1.84% dividend and interest expense), and reports 4.28% a year since "
        "5 Jan 2010 to 30 Oct 2026 net of expenses against 1.50% for 3-month T-bills on the same page: 2.78 points a year over cash for 16.8 years, "
        "which clears the 20%-weight break-evens of M-thresholds (0.42 / 1.47 / 2.14 at correlation 0.0 / 0.3 / 0.5) by 2.36, 1.31 and 0.64 points. "
        "LOSING STRETCHES: simulated strategy, gross of fee, 1880-2016: largest drawdown -24.7%; longest peak-to-recovery 54 months (Feb 1937 - Aug 1941), "
        "then 42 months (Aug 1947 - Feb 1951). Live-fund index net of fees: SG Trend Index -20.4% from May 2024 through May 2025, its second largest drawdown "
        "since 2000, and 16 drawdowns over 10% since 2000 (Cambridge Associates, 19 Aug 2025). "
        "DISPERSION: cross-sectional standard deviation of monthly returns among SG CTA Index constituents averages 2% a month since 2010 (CFM, 7 Mar 2025; fee basis "
        "not stated; taken from a page summary, not re-verified); about 6.9% a year if monthly deviations are independent, which is my assumption. "
        "No primary best-versus-worst fund spread for a named year was found. "
        "BONDS: bond excess return was negative in 2 of the 8 S&P 500 drawdowns of 1985-2018 (1987, 1990) and positive in all 5 after 2000 "
        "(Harvey et al. 2019); a Federal Reserve note of 16 Oct 2026 reports that the low-inflation-era safe-haven behaviour of bonds broke down after 2021; "
        "the SG Trend Index returned +27.35% in 2022, when stocks and bonds fell together (Hedgeweek, 10 Jan 2023)."
    ),
    "rationale": "M000004 gives the bond returns by drawdown; M000005 gives the simulated fee drag and the strategy's own drawdowns. The remaining figures are from the web pages listed in refs, saved under dl/web and checked against the raw HTML except the CFM figures.",
    "refs": ["M000004", "M000005",
             "https://funds.aqr.com/funds/aqr-managed-futures-strategy-fund",
             "https://publishedresearch.cambridgeassociates.com/?p=19140",
             "https://www.cfm.com/steady-trends-the-reality-of-cta-return-dispersion/",
             "https://www.federalreserve.gov/econres/notes/feds-notes/government-bonds-safe-haven-property-and-inflationary-pressures-20261016.html",
             "https://www.hedgeweek.com/flat-december-sees-ctas-complete-record-year-2022/"],
    "evidence": {
        "artifact": REL + "failure_modes.txt", "command": "hand transcription from the sources named on each line; computed lines are marked",
        "quotes": [
            line("failure_modes.txt", "A3. computed from A1, A2"),
            line("failure_modes.txt", "A9. computed from A8"),
            line("failure_modes.txt", "A10. computed, against thresholds.txt"),
            line("failure_modes.txt", "B2. computed from B1", "(Aug 1947 to Feb 1951)"),
            line("failure_modes.txt", "B5. Same source", "18-24 months\""),
            line("failure_modes.txt", "C2. computed from C1", "around the index"),
            line("failure_modes.txt", "D4. Index of live trend funds", "calendar 2022"),
        ]},
    "tags": ["trend-following", "fees", "drawdown-length", "dispersion", "stock-bond-correlation"],
}

for k, m in msgs.items():
    for f in ("subtask", "result", "rationale"):
        lim = {"subtask": 300, "result": 2400, "rationale": 1500}[f]
        assert len(m[f]) <= lim, (k, f, len(m[f]))
    json.dump(m, open(os.path.join(HERE, "msgs", k + ".json"), "w", encoding="utf-8"), indent=1)
    print(k, len(m["result"]))
