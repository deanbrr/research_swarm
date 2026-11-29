import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
msgs = {
    "s1_babu": {
        "kind": "source", "author": "B.1", "round": 1,
        "subtask": "What does published research say caused weak trend-following returns in 2010-2018: loss of ability to profit from trends, less diversification, or smaller market moves?",
        "result": "Babu, Hoffman, Levine, Ooi, Schroeder, Stamelos, 'You Can't Always Trend When You Want', Journal of Portfolio Management vol 46 no 4, March 2020 (authors are AQR employees; Pedersen is not an author). Data: hypothetical time-series momentum backtest, 67 markets (29 commodities, 11 equity indexes, 15 bond markets, 12 currency pairs), 1880 to Dec 2018, net of estimated transaction costs, GROSS of fees, excess of 3-month T-bills. Finding: the 2010-2018 shortfall is attributed to smaller risk-adjusted market moves; trend efficacy and diversification are reported as not materially changed. Footnote 2 gives live figures: SG Trend Index (net of manager fees) Sharpe 0.05 for 1 Jan 2010 to 31 Dec 2018 against 0.28 for 1 Jan 2000 to 31 Dec 2018, and a -19.7% return from the 13 Apr 2015 peak to 31 Dec 2018. Footnote 3 says near-zero cash rates also lowered total returns. The paper does not test crowding directly; a footnote puts dedicated trend assets at 'at least $100 billion' (eVestment, 31 Dec 2018). Publication March 2020; last data Dec 2018.",
        "rationale": "Primary document read in full text (PDF from the publisher's site). No message references.",
        "refs": ["https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/JPM-You-Cant-Always-Trend-When-You-Want.pdf?sc_lang=en"],
        "evidence": {"url": "https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/JPM-You-Cant-Always-Trend-When-You-Want.pdf?sc_lang=en",
                     "quote": "From January 1, 2010, through December 31, 2018, the SG Trend Index realized an annualized Sharpe ratio of 0.05, versus a Sharpe ratio of 0.28 from the inception of the index on January 1, 2000, through December 31, 2018."},
        "tags": ["trend-following", "2010s", "market-moves", "SG-Trend"],
    },
    "s2_aqr2018": {
        "kind": "source", "author": "B.1", "round": 1,
        "subtask": "Did assets in trend-following strategies rise or fall after 2008, and how did the SG Trend Index do before and after early 2009?",
        "result": "AQR, 'Trend Following in Focus', September 2018 (a manager's paper, marked for institutional investors, publicly hosted). (1) Assets, eVestment Managed Futures category: peak about $211 billion in mid-2008, about $124 billion at 30 June 2018; the note says bank-swap exposure is not captured. (2) SG Trend Index (ten largest trend CTAs, net of manager fees, total return): annualized +9.2% for Jan 2000 to Mar 2009 and +1.0% for Apr 2009 to Jun 2018; global 60/40 (MSCI World hedged, Barclays Global Aggregate; gross, no fees) -0.3% and +9.7% over the same two periods. Last data 30 June 2018. Note the split date (end of March 2009, the equity low) was chosen by the authors.",
        "rationale": "Primary document read in full text. No message references.",
        "refs": ["https://www.belmontinvestments.com/cimg/file/articles/49/pdf/180930aqrtrendfollowing.pdf"],
        "evidence": {"url": "https://www.belmontinvestments.com/cimg/file/articles/49/pdf/180930aqrtrendfollowing.pdf",
                     "quote": "Industry assets peaked in mid-2008 at approximately $211 billion, and have largely fallen since. More recent estimates of industry size show roughly $124 billion invested in trend-following strategies."},
        "tags": ["trend-following", "AUM", "crowding", "SG-Trend"],
    },
    "s3_meketa": {
        "kind": "source", "author": "B.1", "round": 1,
        "subtask": "What is the published path of managed-futures assets under management 2000-2025 (BarclayHedge), and the SG Trend Index long-run return and volatility?",
        "result": "Meketa Investment Group whitepaper 'Trend following strategies', December 2025 (investment consultant). BarclayHedge managed-futures AUM, as of Q2 2025: about 10x growth from 2000 to 2013, flat since, peak $365 billion in 2022; share of hedge fund industry AUM peaked about 23.5% in 2012 and was about 6.2% at 30 June 2025. SG Trend Index (net of fees, total return), 1 Jan 2000 to 31 May 2025: annualized return 4.9%, volatility 13.4%; MSCI ACWI 6.2% and 15.6%; Bloomberg US Aggregate 4.0% and 4.2%; correlation of SG Trend with global equities -0.10. This AUM path (rising to 2013, peak 2022) differs from the eVestment path in the AQR 2018 paper (peak 2008, falling). The AUM figures are given as a chart plus these stated points, not as a table.",
        "rationale": "Primary document read in full text (PDF converted with pdftotext). No message references.",
        "refs": ["https://meketa.com/wp-content/uploads/2025/12/MEKETA_Trend-Following.pdf"],
        "evidence": {"url": "https://meketa.com/wp-content/uploads/2025/12/MEKETA_Trend-Following.pdf",
                     "quote": "Managed futures' AUM grew by roughly 10x from 2000 to 2013. Since this high-growth decade, AUM has leveled out, with a peak of $365 billion in 2022."},
        "tags": ["trend-following", "AUM", "BarclayHedge", "SG-Trend"],
    },
    "s4_kurth": {
        "kind": "source", "author": "B.1", "round": 1,
        "subtask": "Does any published study test capacity or crowding as the cause of the post-2008 decline in trend-following returns, by signal speed and by market?",
        "result": "Kurth, Eisler, Rej, Bouchaud, 'Is Trend Still Your Friend? A Microstructural Account of the Demise of Short-Term Trend-Following', arXiv 2607.01550, 2 July 2026 (working paper, not peer reviewed; two authors at Capital Fund Management, a trend manager). Data: about 100 liquid futures, 1995-2025, hypothetical trend signals; Table 1 Sharpe ratios (their convention, costs treatment per paper): fastest signal 0.84 +/- 0.27 for 1995-2009 against 0.12 +/- 0.24 for 2009-2025; slowest signal 0.70 +/- 0.27 against 0.40 +/- 0.26. The paper reports the decline as concentrated in equity-index and currency futures and absent in yields and most commodities, and split by volatility-normalised tick size, not by liquidity. It rejects capacity on four grounds: timing (AUM peaked in 2022, after returns went flat), no recovery after 2018 when liquidity rose, an impact estimate of about 0.1 Sharpe at 1% participation, and equally flat post-2008 returns when costs and one day of execution lag are removed. Last data 2025.",
        "rationale": "Primary document read in full text (arXiv PDF). No message references.",
        "refs": ["https://arxiv.org/pdf/2607.01550"],
        "evidence": {"url": "https://arxiv.org/pdf/2607.01550",
                     "quote": "CTA AUM (Fig. 5) grew through the 2000s, plateaued around 2012, and peaked in 2022 - several years after trend PnL went flat. The temporal ordering is the opposite of what the capacity story predicts."},
        "tags": ["trend-following", "crowding", "capacity", "signal-speed"],
    },
    "s5_lemp": {
        "kind": "source", "author": "B.1", "round": 1,
        "subtask": "Was the weak trend-following performance after 2009 already judged against a two-century backtest, and what did that test say about crowding?",
        "result": "Lemperiere, Deremble, Seager, Potters, Bouchaud, 'Two centuries of trend following', arXiv 1404.3274, April 2014 (authors at Capital Fund Management, a trend manager). Data: futures since 1960 and spot series back to 1800 across commodities, currencies, stock indices, bonds; hypothetical, their Sharpe convention has no risk-free subtraction and costs are not the focus. Reported: t-stat about 5 since 1960 and about 10 since 1800; trend Sharpe 0.6, 0.57, 0.81 and 0.99 for the 50-year periods 1800-1850, 1850-1900, 1900-1950 and after 1950; performance 'virtually flat' since 2011 is described as compatible with a statistical fluctuation; long trends show no statistical degradation while shorter trends 'have significantly withered'. Published 2014; last data about 2013, so it predates most of the post-2010 period.",
        "rationale": "Primary document read in full text (arXiv PDF). No message references.",
        "refs": ["https://arxiv.org/pdf/1404.3274"],
        "evidence": {"url": "https://arxiv.org/pdf/1404.3274",
                     "quote": "Therefore, the suggestion that long-term trend-following has become over-crowded is not borne out by our analysis, and is compatible with our estimate that CTAs only contribute a few percent of market volumes."},
        "tags": ["trend-following", "crowding", "long-sample"],
    },
}
for k, v in msgs.items():
    for f, lim in (("subtask", 300), ("result", 2400), ("rationale", 1500)):
        assert len(v[f]) <= lim, (k, f, len(v[f]))
    json.dump(v, open(os.path.join(HERE, f"msg_{k}.json"), "w", encoding="utf-8"), ensure_ascii=True, indent=1)
    print(k, len(v["result"]))
