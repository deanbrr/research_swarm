import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = "groups/B/seat-1/splits.txt"
CMD = "cd groups/B/seat-1 && uv run --no-project --python 3.12 python splits.py > splits.txt"
MS = "https://moneyscience.org/articles/managed-futures.php"
WE = "https://www.welton.com/performance-drivers-return-for-quant-macro-and-trend-following/"
AT = "https://www.aussieturtles.com/battle-of-the-trend-following-indexes-december-2025/"
AG1 = "https://www.autumngold.com/includes_new/index_performance_history.php?id=2100"
AG2 = "https://www.autumngold.com/includes_new/index_performance_history.php?id=113235"
HU = "https://www.TrendFollowing.com/whitepaper/Century_Evidence_Trend_Following.pdf"

msgs = {
    "f1_split": {
        "kind": "fact", "author": "B.1", "round": 1,
        "subtask": "Red-team (a): does the before/after gap in CTA index returns shrink or reverse when the 2010 split is moved to 2008, 2009, 2011, 2012 or the sample is extended from 2019 to 2025?",
        "result": "No: the gap is present at every split and survives extension to 2025, on two published CTA indices. AutumnGold AG CTA Index and AG Systematic CTA Index, monthly returns 2000-2025 (pages fetched 29 Nov 2026; total return including collateral interest, not excess of T-bills; the pages do NOT state fee basis or construction, so survivorship or backfill bias in early years cannot be excluded). AG CTA Index, CAGR before minus CAGR after, post period ending 2019 / ending 2025: split 2008 10.69 / 9.97 pts; 2009 12.60 / 11.37; 2010 11.66 / 10.29; 2011 12.27 / 10.45; 2012 10.41 / 8.65. CAGR/vol (not a Sharpe ratio): split 2010 1.75 before, 0.29 for 2010-2019, 0.64 for 2010-2025. AG Systematic CTA Index, split 2010: 12.85% before, 0.85% for 2010-2019, 2.42% for 2010-2025; negative calendar years 0 of 10 before, 6 of 16 after. Extension to 2025 narrows the gap by 1 to 2 pts and does not reverse it. Rolling 10-calendar-year windows of the AG CTA Index (27 windows, 1990-1999 to 2016-2025): 2010-2019 ranks 2nd lowest, 2011-2020 lowest, 2016-2025 8th lowest. Limits: the 'before' period is 8 to 12 years that include the 2000-2002 and 2008 equity bear markets; these indices are broad CTA averages with about 5% volatility and returned about 4% to 5% in 2022, so they understate what concentrated trend indices did that year.",
        "rationale": "Computed by splits.py from the saved text of the two AutumnGold index pages (URLs in refs); output in splits.txt. No message references.",
        "refs": [AG1, AG2],
        "evidence": {"artifact": ART, "command": CMD, "quotes": [
            "AG CTA Index split 2008: CAGR gap pre minus post-to-2019 = 10.69 pts; pre minus post-to-2025 = 9.97 pts; CAGR/vol pre 1.76 vs post-to-2019 0.56 vs post-to-2025 0.78",
            "AG CTA Index split 2010: CAGR gap pre minus post-to-2019 = 11.66 pts; pre minus post-to-2025 = 10.29 pts; CAGR/vol pre 1.75 vs post-to-2019 0.29 vs post-to-2025 0.64",
            "AG CTA Index split 2012: CAGR gap pre minus post-to-2019 = 10.41 pts; pre minus post-to-2025 = 8.65 pts; CAGR/vol pre 1.55 vs post-to-2019 0.21 vs post-to-2025 0.68",
            "AG Systematic CTA Index split 2010: CAGR gap pre minus post-to-2019 = 12.00 pts; pre minus post-to-2025 = 10.43 pts; CAGR/vol pre 1.58 vs post-to-2019 0.15 vs post-to-2025 0.46",
            "AG CTA Index window 2010-2019: CAGR 1.39%  CAGR/vol 0.29  rank 2 of 27 (1 = lowest CAGR)",
            "AG CTA Index window 2016-2025: CAGR 3.10%  CAGR/vol 0.83  rank 8 of 27 (1 = lowest CAGR)",
        ]},
        "tags": ["trend-following", "split-robustness", "red-team", "CTA-index"],
    },
    "f2_sgtrend": {
        "kind": "fact", "author": "B.1", "round": 1,
        "subtask": "SG Trend Index (live, net of manager fees): what did it return before 2010, in 2010-2019 and in 2020-2025, and is the post-2020 recovery carried by 2022 alone?",
        "result": "SG Trend Index = ten largest trend-following CTAs, equal weight, net of managers' fees, total return including collateral interest. Published figures: +9.2% a year Jan 2000-Mar 2009 and +1.0% a year Apr 2009-Jun 2018 (M000011); Sharpe 0.05 for 2010-2018 against 0.28 for 2000-2018 (M000010); +1.8% a year in the 2010s against a 5.7% full-record average (Welton, 2 Jun 2023); 4.9% a year, volatility 13.4%, Jan 2000-May 2025 (M000012); calendar years 2022 +27.35%, 2023 -4.17%, 2024 +2.66%, 2025 +2.39%; ten years to Dec 2025 3.67% a year against 2.18% for 3-month T-bills; +49.0% cumulative Jan 2020-Dec 2025, i.e. 6.9% a year. Derived by my arithmetic from those figures (rounded inputs from different publishers, about +/- 0.3 pts): 2010-2025 3.67% a year; 2010-2025 excluding 2022 2.26% a year; 2020-2025 excluding 2022 3.19% a year; 2010-2015 3.68% a year; 2016-2019 -0.95% a year; excess over T-bills for the ten years to Dec 2025 1.49 pts a year. Reading the numbers: the 2020-2025 rate (6.9%) is below the Jan 2000-Mar 2009 rate (9.2%), and more than half of the 2020-2025 gain comes from 2022; the index still gained 27.35% in 2022, a year in which the same source reports a 60/40 US stock/bond mix lost 15.79%. Not available: a public calendar-year table for 2000-2021, so volatility and Sharpe by sub-period and in-portfolio statistics could not be computed.",
        "rationale": "M000010 supplies the 2010-2018 and 2000-2018 Sharpe ratios; M000011 the 9.2% and 1.0% period returns; M000012 the 4.9% and 13.4% figures. The 2022-2025 calendar years and the T-bill comparison are from the MoneyScience page (citing SEC fund filings), the 1.8% decade figure from Welton, the +49.0% figure from Aussie Turtles (URLs in refs). Derived lines are computed by splits.py and saved in splits.txt.",
        "refs": ["M000010", "M000011", "M000012", MS, WE, AT],
        "evidence": {"artifact": ART, "command": CMD, "quotes": [
            "SG Trend derived 2010-2025 (16 years) annualized = 3.67%",
            "SG Trend derived 2020-2025 excluding 2022 (5 years) annualized = 3.19%",
            "SG Trend derived 2010-2025 excluding 2022 (15 years) annualized = 2.26%",
            "SG Trend derived 2016-2019 (4 years) cumulative = -3.76%, annualized -0.95%",
            "SG Trend derived excess over 3-month T-bills, 10 years to Dec 2025 = 1.49 pts a year",
            "source figure: 10 years to Dec 2025: 3.67% a year vs 2.18% for 3-month T-bills; 5 years: 6.98% vs 3.17% (MoneyScience)",
        ]},
        "tags": ["trend-following", "SG-Trend", "post-2010", "single-year-recovery"],
    },
    "f3_longsample": {
        "kind": "fact", "author": "B.1", "round": 1,
        "subtask": "Where does trend following's weak 2010-2018 result fall in the distribution of earlier decades from a long-sample backtest (1880-2013)?",
        "result": "Hurst, Ooi, Pedersen, 'A Century of Evidence on Trend-Following Investing', AQR, Fall 2014 version, Exhibit 1: hypothetical time-series momentum backtest across four asset classes, Jan 1880-Dec 2013, after simulated transaction costs and after hypothetical 2-and-20 fees; returns are total returns, Sharpe is net of fees. Net Sharpe by period: 1880s 0.27, 1890s 0.73, 1900s 0.34, 1910s 0.13, 1920s 1.09, 1930s 0.74, 1940s 0.99, 1950s 1.45, 1960s 0.56, 1970s 1.70, 1980s 0.96, 1990s 0.98, 2000-2013 0.62; full sample 0.77; minimum 0.13, median 0.74. Three of the 13 periods are below 0.35; none is at or below 0.05, the live SG Trend Index Sharpe for 2010-2018 reported in M000010. So the live 2010-2018 figure lies below every decade of this backtest, and close to its weakest decade (1910s, 0.13). The two are different objects: one fixed hypothetical rule with assumed costs against live managers, and the live index has only 2000 onward as its own history; the comparison is indicative, not a test. The backtest ends in 2013 and has no 2010s decade of its own. The 2017 journal version (to 2016) and Babu et al. (to 2018) give per-decade figures only as images.",
        "rationale": "M000010 supplies the live SG Trend Sharpe of 0.05 for 2010-2018. Decade figures transcribed from the 2014 AQR paper (URL in refs) into splits.py; pdftotext shifts the table rows by one line, so the rows were realigned in order of appearance and checked for consistency (net return minus plausible cash rate, divided by volatility, reproduces each Sharpe to within rounding).",
        "refs": ["M000010", HU],
        "evidence": {"artifact": ART, "command": CMD, "quotes": [
            "Hurst decade 1910-1919: gross-of-fee return 8.3%  net-of-2/20 return 5.7%  volatility 12.6%  net Sharpe 0.13",
            "Hurst decade 2000-2013: gross-of-fee return 11.3%  net-of-2/20 return 7.9%  volatility 9.6%  net Sharpe 0.62",
            "Hurst net Sharpe by period: min 0.13, median 0.74, max 1.70; full sample 1880-2013 net Sharpe 0.77",
            "Number of the 13 backtest periods with net Sharpe at or below 0.05 (the SG Trend live figure for 2010-2018): 0",
            "Number of the 13 backtest periods with net Sharpe below 0.35: 3",
        ]},
        "tags": ["trend-following", "long-sample", "regime-luck", "decades"],
    },
    "d1_deadend": {
        "kind": "dead_end", "author": "B.1", "round": 1,
        "subtask": "Can crowding in trend following be tested with public data: year-by-year strategy assets against returns, or regulator/central-bank data on trend-follower positioning?",
        "result": "Not with what is publicly reachable. (1) The two public asset series disagree on direction after 2008: BarclayHedge managed futures rises about 10x from 2000 to 2013 and peaks at $365 billion in 2022 (M000012); eVestment peaks at about $211 billion in mid-2008 and falls to about $124 billion by June 2018 (M000011). Neither is published as a table, so no year-by-year assets-versus-return test was run. (2) No BIS, ECB, Federal Reserve or CFTC publication on trend-follower positioning was found in one targeted search; CFTC Commitments of Traders classify by trader type, not by strategy, and were not downloaded. (3) The only position-share estimates found come from trend managers (interested parties). (4) SG Trend calendar-year returns for 2000-2021 and the BarclayHedge CTA Index table are not on a public page (licensed, or redirected). (5) Baltas and Kosowski was not read (link returned a stub). (6) In-portfolio statistics before and after 2010 were not computed for lack of a public monthly series. Data that would decide claim 2: strategy-level positions by market and year, or a consistent annual assets series, set against per-market trend returns.",
        "rationale": "M000011 and M000012 are the two conflicting asset series. The attempts and what each returned are listed in deadends.txt.",
        "refs": ["M000011", "M000012"],
        "evidence": {"artifact": "groups/B/seat-1/deadends.txt", "quotes": [
            "result: the two public AUM series disagree on direction after 2008, so a year-by-year AUM-versus-return test could not be run.",
            "result: no regulator or central-bank evidence either way on crowding; data that would decide it = strategy-level positions by market and year.",
            "result: only period figures and four calendar years (2022-2025) are public; years 2000-2021 by calendar year were not found.",
        ]},
        "tags": ["trend-following", "crowding", "data-gap", "positioning"],
    },
}
for k, v in msgs.items():
    for f, lim in (("subtask", 300), ("result", 2400), ("rationale", 1500)):
        assert len(v[f]) <= lim, (k, f, len(v[f]))
    art = v["evidence"]["artifact"].split("/")[-1]
    txt = open(os.path.join(HERE, art), encoding="utf-8").read()
    for q in v["evidence"]["quotes"]:
        assert q in txt, (k, q)
        assert 6 <= len(q) <= 300, (k, len(q))
    json.dump(v, open(os.path.join(HERE, f"msg_{k}.json"), "w", encoding="utf-8"), ensure_ascii=True, indent=1)
    print(k, len(v["result"]))
