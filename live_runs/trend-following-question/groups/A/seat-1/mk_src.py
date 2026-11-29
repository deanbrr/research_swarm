import json
M = {}
M['s1'] = dict(kind='source', author='A.1', round=1,
  subtask="Where is a public monthly return series of a time-series momentum (trend-following) backtest, and what does it include and exclude?",
  result="AQR data library file 'Time Series Momentum: Factors, Monthly' (xlsx). Monthly EXCESS returns of the long/short TSMOM factor, an updated and extended version of the factors in Moskowitz, Ooi and Pedersen (2012), Journal of Financial Economics 104(2), 228-250. Signal: 12-month time-series momentum, 1-month holding period. Instruments per the file header: global equity indices, currencies, fixed income and commodities. Period in the copy downloaded 2026-11-29: January 1985 to May 2026 (497 months). Hypothetical backtest. The data sheet deducts no fees and states no trading-cost deduction (treated here as gross of both). The file says AQR reconstructs the full history each time the returns are updated, so it is not a frozen live record.",
  rationale="Primary data file used for the long backtest rows of the group A table. Downloaded copy is dl/tsmom.xlsx in the seat directory.",
  refs=["https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/Time-Series-Momentum-Factors-Monthly.xlsx"],
  evidence=dict(url="https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/Time-Series-Momentum-Factors-Monthly.xlsx",
                quote="The TSMOM factor here is a 12-month time series momentum strategy with a 1-month holding period."),
  tags=["trend-following", "backtest", "data", "gross"])
M['s2'] = dict(kind='source', author='A.1', round=1,
  subtask="How is the SG Trend Index built: which managers, net of which fees, and what does the methodology say about survivorship and backfill?",
  result="SG Trend Index construction methodology (Societe Generale Prime Services, PDF read 2026-11-29). January 2013 to present: the largest 10 managers by assets that trade a primarily futures-based strategy, are an industry recognized trend follower as determined by SG, are open to new investment and report daily returns net of fees; equal weighted; rebalanced and reconstituted annually on 1st January; inception 1st January 2000; performance net of all fees of the constituent programs only. January 2000 to December 2012: a subset of the SG CTA Index under the same criteria. The document contains no statement on backfill, on how the 2000-2012 history was assembled, or on the treatment of a constituent that closes during a year. Selection is by size at each 1st January, so each year's members are managers that had already grown large; fees of an investor's own access vehicle are not deducted.",
  rationale="Primary methodology document for the live net-of-fee manager index named in the charter; bears on red-team item (b), index construction.",
  refs=["https://wholesale.banking.societegenerale.com/fileadmin/indices_feeds/SG_Trend_Index_Methodology.pdf"],
  evidence=dict(url="https://wholesale.banking.societegenerale.com/fileadmin/indices_feeds/SG_Trend_Index_Methodology.pdf",
                quote="Index performance is net of all fees (constituent programs only)"),
  tags=["SG Trend Index", "methodology", "survivorship", "net of fees"])
M['s3'] = dict(kind='source', author='A.1', round=1,
  subtask="What did Hurst, Ooi and Pedersen's century-long trend-following backtest assume about fees and costs, and what did a 20% allocation do to a 60/40 portfolio?",
  result="Hurst, Ooi and Pedersen, 'A Century of Evidence on Trend-Following Investing', Journal of Portfolio Management, Fall 2017, 44(1). Period January 1880 to December 2016; 67 markets (equity indices, bonds, currencies, commodities); 1-, 3- and 12-month time-series momentum, 10% ex ante volatility target, monthly rebalancing. Hypothetical. Net returns subtract a simulated 2% management fee and 20% performance fee (annual high-water mark) and transaction costs from proprietary 2012 estimates, assumed twice as high 1993-2002 and six times as high 1880-1992; futures roll costs are stated as not included. Exhibit 3 combines 80% in a US 60/40 portfolio (gross of fees and costs) with 20% in the strategy (net of fees and costs); the text states the outcome as quoted. The numerical exhibits are images in the PDF and their figures could not be extracted as text, so no number from the exhibits is used here.",
  rationale="Primary document for the long net-of-assumed-fee backtest named in the charter leads; confirms the lead exists and what it assumes. Text copy: dl/hurst.txt.",
  refs=["https://fairmodel.econ.yale.edu/ec439/hurst.pdf"],
  evidence=dict(url="https://fairmodel.econ.yale.edu/ec439/hurst.pdf",
                quote="allocation reduced the maximum portfolio drawdown, lowered portfolio volatility, and increased portfolio returns"),
  tags=["trend-following", "century backtest", "fees", "60/40"])
M['s4'] = dict(kind='source', author='A.1', round=1,
  subtask="What did investors in CTAs (managed futures managers) actually keep after fees once database backfill and survivorship are removed?",
  result="Bhardwaj, Gorton and Rouwenhorst, 'Fooling Some of the People All of the Time: The Inefficient Performance and Persistence of Commodity Trading Advisors', NBER Working Paper 14424, October 2008. Data: CTAs reporting to Lipper-TASS, 1994-2007, net of manager fees. After removing backfilled and survivor-only returns the average CTA return was 4.9% per year, 85 basis points over T-bills and statistically indistinguishable from zero, against 9.4% for all funds including backfill (average backfilled return 11.3%). The authors estimate gross excess returns before fees of 5.4% per year. The paper covers all CTAs, not trend followers only, ends in 2007 (before 2008), and reports average fund returns, not the effect on a stock and bond portfolio.",
  rationale="Study of investable net returns named in the charter leads; it is the comparison red-team item (b) asks for against manager-index construction. Text copy: dl/bgr.txt.",
  refs=["https://www.nber.org/system/files/working_papers/w14424/w14424.pdf"],
  evidence=dict(url="https://www.nber.org/system/files/working_papers/w14424/w14424.pdf",
                quote="correction for survivorship bias and backfill bias would lower the average return to CTAs by"),
  tags=["CTA", "net of fees", "backfill bias", "survivorship"])
M['s5'] = dict(kind='source', author='A.1', round=1,
  subtask="Is there a published sceptical test of the statistical evidence for time-series momentum?",
  result="Huang, Li, Wang and Zhou, 'Time series momentum: Is it there?', Journal of Financial Economics 135(3), 2020, pages 774-794. The abstract page (read 2026-11-29) reports that asset-by-asset regressions of next-month return on the past 12-month return show little evidence of predictability, that the large pooled-regression t-statistic does not exceed bootstrap critical values, and that the TSM strategy is profitable but performs about the same as a strategy based on the historical sample mean that needs no predictability. Only the abstract was read; the paper's sample and tables were not checked. The paper is about predictability, not about the portfolio combination.",
  rationale="Confirms the charter lead exists and what its abstract says; not used for any number in the table.",
  refs=["https://ideas.repec.org/a/eee/jfinec/v135y2020i3p774-794.html"],
  evidence=dict(url="https://ideas.repec.org/a/eee/jfinec/v135y2020i3p774-794.html",
                quote="asset-by-asset time series regressions reveal little evidence of TSM, both in- and out-of-sample"),
  tags=["time-series momentum", "statistical test", "sceptic"])
for k, v in M.items():
    json.dump(v, open('msgs/%s.json' % k, 'w', encoding='utf-8'), indent=1)
