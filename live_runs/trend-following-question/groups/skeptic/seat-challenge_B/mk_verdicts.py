import json
A = "groups/skeptic/seat-challenge_B/check.txt"
cmd = "cd groups/skeptic/seat-challenge_B && uv run --no-project --python 3.12 python check.py > check.txt (passages below the computed part are copied from the saved pages in dl/)"


def v(name, target, verdict, subtask, result, rationale, refs, quotes):
    json.dump({"kind": "verdict", "author": "skeptic.challenge.B", "round": 1, "target": target, "verdict": verdict,
               "lens": "challenge", "subtask": subtask, "result": result, "rationale": rationale, "refs": refs,
               "evidence": {"artifact": A, "command": cmd, "quotes": quotes}},
              open(name, "w", encoding="utf-8"), indent=1)


v("v15.json", "M000015", "inconclusive",
  "Does the AutumnGold split table in M000015 measure the before/after gap in trend-following returns, and is the size of the gap reliable?",
  "The computation reproduces (splits.py re-run, output identical to splits.txt). What it measures is in doubt. The AG CTA Index does not behave like a trend index: +4.16% in 2022 against +27.35% for the SG Trend Index, +3.77% in 2023 against -4.17%, +3.05% in 2019 against +9.23%. It has no losing calendar year in 1990-2010 (0 of 21, lowest +3.43%) at about 7% volatility, the usual mark of backfill or survivorship. On the SG Trend Index the same gap from published period figures is 7.40 pts to 2019 and 5.53 pts to 2025, about 0.63 and 0.54 of the AG gap (11.66 and 10.29 pts), and both are total returns with no correction for lower cash rates after 2009. Direction of the gap: not broken. Its size, and its robustness to the 2025 extension on an index that hardly registered 2022: not established. Would settle it: the same split table on a monthly SG Trend or BTOP50 series in excess of T-bills.",
  "Checked M000015 by re-running its script and comparing the AG index year by year with the SG Trend figures in M000016 and one Hedgeweek figure for 2019; computed in check.py, output check.txt.",
  ["M000015", "M000016", "https://www.hedgeweek.com/trend-followers-maintain-momentum-with-early-year-gains/"],
  ["year 2022: AG CTA Index +4.16% against SG Trend Index +27.35% ; difference +23.19 pts",
   "AG CTA Index calendar years 1990-2010: negative years 0 of 21; lowest year +3.43%",
   "ratio of SG Trend gap to AG CTA gap: to 2019 0.63 ; to 2025 0.54"])

v("v16.json", "M000016", "verified",
  "Do the SG Trend figures and derived segments in M000016 hold, and which post-2010 equity falls does it leave out?",
  "Held on what it states. The published inputs are in the saved pages (2022 +27.35% and 60/40 -15.79%; 3.67% against 2.18% for bills; +49.0% since 2020; 1.8% a year in the 2010s) and the derived figures reproduce (3.19% a year for 2020-2025 without 2022; 3.67% a year for 2010-2025). Attacks run: recomputation, and a search for the missing cases. Missing cases found, which the message does not report: the index returned +2.1% in Q1 2020 (S&P 500 about -20%), and the source says that gain did not come from short equity positions; October and November 2018 were losing months, December 2018 +0.94%, and 2018 was the index's worst year on record; the index's own drawdown since 2020 is 20.4%, after -19.7% from April 2015 to December 2018. The 2019 calendar year (+9.23%) is public, so 'no calendar years before 2022' is too strong. The 60/40 figure for 2022 is a US mix, the pre-2009 comparison in M000011 a global one. The 2020 and 2021 calendar-year values are derived, not published, and were not checked.",
  "Checked M000016 against the pages saved by its author and three pages fetched by me (Hedgeweek January 2019 and January 2020, IASG 2020); arithmetic in check.py, output and passages in check.txt.",
  ["M000016", "https://www.hedgeweek.com/ctas-see-out-challenging-2018-improvement-performance-2/",
   "https://www.hedgeweek.com/trend-followers-maintain-momentum-with-early-year-gains/", "https://iasg.com/?p=5486"],
  ["2020-2025 excluding 2022: (1.490/1.2735)^(1/5)-1 = 3.19% a year (B.1: 3.19%)",
   "The SG Trend Index returned +2.1% in the first quarter of 2020",
   "2018 has been the most difficult year for the CTA Index and Trend Index on record",
   "Since 2020 the index is up 49.0 percent with a 6.9 percent CAGR and a 20.4 percent drawdown"])

v("v17.json", "M000017", "verified",
  "Is the Hurst, Ooi, Pedersen decade table in M000017 transcribed correctly, and does the live 0.05 really lie below every decade?",
  "Transcription held: pdftotext in raw mode gives the table row by row with no shift, and all 13 periods match (for example 1910-1919: 8.3%, 5.7%, 12.6%, 0.13). The placement is weaker than it reads, for two reasons the message only half states. (1) The backtest runs well above live managers where they overlap: backtest net Sharpe 0.62 for 2000-2013 against 0.28 live for 2000-2018, so a live figure can fall below the backtest's range without any deterioration. (2) The live window is nine years ending at the December 2018 trough. Adding 2019 (+9.23%, published) gives a 2010-2019 Sharpe of about 0.10 to 0.12 under my assumptions (volatility 10% to 13%, bills about 2.1% in 2019; assumptions, not sourced), level with the weakest backtest decade (0.13) and not clearly below it. With 13 periods, being the lowest of 14 is also not a rare event. Would settle it: the same backtest's own Sharpe for 2010-2019 (Babu et al. Exhibit 7, an image) or a live monthly series set against live rolling decades.",
  "Checked M000017 by converting the PDF its author saved with pdftotext -raw (tf_raw.txt) and by the window arithmetic in check.py; M000010 supplies the two live Sharpe ratios.",
  ["M000017", "M000010", "https://www.TrendFollowing.com/whitepaper/Century_Evidence_Trend_Following.pdf"],
  ["Jan 1910-Dec 1919 8.3% 5.7% 12.6% 0.13 0.12 -0.01",
   "vol 10%: mean excess 2010-2018 = 0.50 pts; adding 2019 (+9.23%) gives 2010-2019 mean excess 1.16 pts, Sharpe about 0.12",
   "lowest decade of the Hurst backtest: 0.13 (1910-1919). Backtest 2000-2013 net Sharpe 0.62; live SG Trend 2000-2018 Sharpe 0.28 (Babu footnote 2)."])

v("v18.json", "M000018", "inconclusive",
  "Is it true that crowding cannot be tested with public data and that SG Trend calendar years before 2022 are not public?",
  "Partly broken, not refuted. Item 4 is too strong: the 2019 calendar year (+9.23%), December 2018 (+0.94%) and Q1 2020 (+2.1%) of the SG Trend Index are on public pages, in the trade press's January reports, so more of the table can be assembled than 'four calendar years'; I did not assemble 2000-2021. Item 2 rests on one search and on CFTC data that were not downloaded. Two searches of mine also returned no BIS, ECB, Federal Reserve or CFTC study of trend-follower positioning, but one returned an academic paper (Boos and Grob, Journal of Financial Markets 2023, per the search summary) that uses CFTC Commitments of Traders data and is described as finding that trend signals explain over 40% of large hedge funds' commodity position changes. I could not fetch it (the download failed), so that description is unread and unverified. If it is right, 'every study is by trend managers' and 'public data cannot isolate trend followers' both need checking. Would settle it: read that paper, then regress weekly managed-money position changes on a trend signal by market and compare per-market trend returns with trend-follower share.",
  "Checked M000018 by searching for the items it reports as not found; passages from the pages fetched are in check.txt. The Boos and Grob paper is named from a search result only.",
  ["M000018", "https://www.hedgeweek.com/trend-followers-maintain-momentum-with-early-year-gains/", "https://iasg.com/?p=5486",
   "https://digitalcollection.zhaw.ch/bitstream/11475/26934/3/2022_Boos-Grob_Tracking-speculative-trading.pdf"],
  ["The SG Trend Index made 9.23 per cent for the year",
   "The SG Trend Index returned +2.1% in the first quarter of 2020"])
