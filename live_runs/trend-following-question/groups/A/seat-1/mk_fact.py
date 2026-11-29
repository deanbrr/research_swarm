import json, re
lines = open('results.txt', encoding='utf-8').read().splitlines()
sec = {}; cur = None
for ln in lines:
    m = re.match(r'==== (\w+) ', ln)
    if m: cur = m.group(1); sec[cur] = []
    elif cur: sec[cur].append(ln)

def q(s, *subs, maxlen=300):
    hits = [l for l in sec[s] if all(x in l for x in subs)]
    assert len(hits) == 1, (s, subs, len(hits))
    l = hits[0].strip()
    if len(l) > maxlen:
        l = l[:maxlen]; l = l[:l.rfind(' ')]
        l = l.rstrip(' |(')
    return l

ART = 'groups/A/seat-1/results.txt'
CMD = 'cd groups/A/seat-1 && uv run --with openpyxl --with numpy python -I combine.py > results.txt   (inputs in dl/: AQR TSMOM xlsx, Ken French factors csv, FRED DGS10 csv, Yahoo monthly adjusted prices)'
SRC = ['M000019', 'M000020', 'M000021', 'M000022']
M = {}
M['f1'] = dict(kind='fact', author='A.1', round=1,
  subtask="Long backtest: what did adding 10/20/30% time-series momentum do to a US 60/40 portfolio's Sharpe ratio and worst drawdown, 1985-2026, by decade, gross and net of assumed fees?",
  result=("Record: AQR TSMOM factor (12-month time-series momentum; equity index, bond, currency, commodity futures/forwards), Jan 1985-May 2026, monthly, hypothetical, GROSS of fees and trading costs. Stocks = CRSP US market (Ken French), bonds = 10y Treasury return from FRED DGS10, both gross; monthly rebalance, sleeve funded pro rata, no rebalancing cost. "
          "Standalone trend: excess return 12.25%/yr, vol 12.49%, Sharpe 0.981, max drawdown -24.8%, correlation -0.07 with stocks, 0.23 with bonds. "
          "60/40 Sharpe / max drawdown at 0, 10, 20, 30% trend: 0.703 / -28.8%; 0.835 / -23.9%; 0.970 / -18.7%; 1.091 / -13.3%. "
          "Change in Sharpe at 20% by decade: 1985-89 +0.247, 1990-99 +0.359, 2000-09 +0.381, 2010-19 +0.029, 2020-26 +0.133. "
          "Red team (a): best trend year is 1998 (+47.6%); with the trend sleeve earning only T-bills in its two best years (1985, 1998) the change in Sharpe at 20% is +0.236 and the drawdown change is unchanged at +10.1pp. Block bootstrap of the Sharpe change: 5th percentile +0.186. Rolling 10-year windows: Sharpe change positive in 99.2% of 378 windows, minimum -0.037 (window starting 2009-03). "
          "After a simulated 2% + 20% fee (annual high-water mark; no trading costs deducted) the fee drag is 4.34%/yr; 60/40 + 20% trend has Sharpe 0.869 and max drawdown -20.3% (changes +0.166, +8.5pp), and the 2010-19 change in Sharpe is -0.062. "
          "These numbers describe a paper portfolio whose history is rebuilt by its publisher; 1985-2009 is the sample of the paper that proposed the rule."),
  rationale="Computed by combine.py from the data file described in M000019; fee rule follows the appendix of the paper in M000021. Sections A1 and A2 of results.txt.",
  refs=['M000019', 'M000021', 'file:groups/A/seat-1/combine.py'],
  evidence=dict(artifact=ART, command=CMD, quotes=[
      q('A1', 'STANDALONE trend'), q('A1', 'FULL | base 60/40 | trend weight  0%'), q('A1', 'FULL | base 60/40 | trend weight 20% pro rata'),
      q('A1', 'DECADE 2010-2019'), q('A1', 'two best years'), q('A1', 'BOOTSTRAP'),
      q('A2', 'FULL | base 60/40 | trend weight 20% pro rata'), q('A2', 'DECADE 2010-2019')]),
  tags=['trend-following', 'backtest', '60/40', 'by decade', 'gross', 'assumed fees'])

M['f2'] = dict(kind='fact', author='A.1', round=1,
  subtask="Live net-of-fee record: what did adding 10/20/30% of an investable managed-futures fund basket do to a US 60/40 portfolio since 2010, and does the gain survive dropping the best trend year?",
  result=("Record: equal-weight basket of 17 US managed-futures mutual funds and ETFs (Yahoo adjusted NAV, NET of all fund expenses and trading costs paid), each from its first month, Sep 2010-Sep 2026 (193 months; 3 funds at the start, 17 at the end). Only funds still quoted in Nov 2026 are included, so the basket is biased upward by survivorship. Stocks = CRSP US market, bonds = 10y Treasury, gross; monthly rebalance, pro rata funding. "
          "Standalone basket: excess return 2.63%/yr, vol 8.44%, Sharpe 0.311, max drawdown -16.6%, correlation -0.01 with stocks, -0.09 with bonds. "
          "60/40 Sharpe / max drawdown at 0, 10, 20, 30%: 0.895 / -21.5%; 0.926 / -17.3%; 0.950 / -12.8%; 0.959 / -8.5%. Compound return falls from 9.64% to 8.59% at 20%. "
          "By sub-period at 20%: Sep 2010-2019 Sharpe change -0.118, drawdown change +0.8pp; 2020-Sep 2026 Sharpe change +0.124, drawdown change +8.7pp. "
          "Red team (a): the best basket year is 2022 (+21.1%). Dropping 2022 from all series the Sharpe change at 20% is -0.024 (full sample +0.055) and the drawdown change +2.2pp (full sample +8.7pp). Keeping stocks and bonds in 2022 but letting the sleeve earn T-bills that year: Sharpe change -0.001, drawdown change +4.1pp. "
          "The Sharpe improvement in the live net record therefore rests on one year; about half or less of the drawdown reduction remains without it. Block bootstrap of the Sharpe change at 20%: 5th percentile -0.074, median +0.046, positive in 74.7% of draws. "
          "Break-even: an extra 2.05%/yr drag on the basket removes the full-sample Sharpe gain. The record contains no 2008."),
  rationale="Computed by combine.py, sections B0 and B1 of results.txt. The basket stands in for the SG Trend Index (methodology in M000020), whose return history is not public. M000022 documents the size of survivorship and backfill effects in CTA data, which is the direction of the bias in a survivors-only basket.",
  refs=['M000020', 'M000022', 'file:groups/A/seat-1/combine.py'],
  evidence=dict(artifact=ART, command=CMD, quotes=[
      q('B1', 'STANDALONE trend'), q('B1', 'FULL | base 60/40 | trend weight  0%'), q('B1', 'FULL | base 60/40 | trend weight 20% pro rata'),
      q('B1', 'DECADE 2010-2019'), q('B1', 'DECADE 2020-2026'), q('B1', 'REDTEAM-A drop year 2022'),
      q('B1', 'only T-bill in 2022'), q('B1', 'BOOTSTRAP')]),
  tags=['managed futures', 'live', 'net of fees', '60/40', 'red-team', '2022'])

M['f3'] = dict(kind='fact', author='A.1', round=1,
  subtask="How large is the gap between the gross time-series momentum backtest and investable managed-futures funds over the same years, and how did the backtest do after its publication sample ended?",
  result=("Overlap Sep 2010-May 2026 (189 months). Live net fund basket (17 US managed-futures mutual funds/ETFs, survivors only, net of fund expenses): excess return 2.47%/yr, vol 8.46%, Sharpe 0.292. Gross AQR TSMOM backtest (no fees, no costs): excess return 5.13%/yr, vol 13.06%, Sharpe 0.393. Monthly correlation between the two 0.73. "
          "Sharpe gap 0.100, equal to 1.00%/yr at 10% volatility; regression of live on backtest excess returns: beta 0.475, alpha 0.04%/yr. The gap is not stable: Sep 2010-2019 live Sharpe 0.126 against backtest 0.444; 2020-May 2026 live 0.511 against backtest 0.318. "
          "The larger difference is inside the backtest itself: Sharpe 1.411 (excess 16.84%/yr) over 1985-2009, the sample of the 2012 paper, against 0.402 (excess 5.25%/yr) over 2010-May 2026. "
          "So over the overlap the fund basket and the backtest agree that standalone trend-following Sharpe has been roughly 0.3 to 0.4 since 2010; the 1985-2009 backtest level is about three and a half times that. The gap estimate is a lower bound on fees and costs because the basket excludes dead funds and the funds do not run the same rule as the backtest."),
  rationale="Computed by combine.py, section C of results.txt, from the series in M000019 and the fund basket defined in section B0.",
  refs=['M000019', 'file:groups/A/seat-1/combine.py'],
  evidence=dict(artifact=ART, command=CMD, quotes=[
      q('C', 'GAP live basket'), q('C', 'GAP gross backtest'), q('C', 'GAP Sharpe'), q('C', 'GAP regression'),
      q('C', 'GAP 2010-2019'), q('C', 'GAP 2020-2026'), q('C', 'BACKTEST SPLIT 1985-2009'), q('C', 'BACKTEST SPLIT 2010-2026')]),
  tags=['implementation gap', 'fees', 'post-publication', 'trend-following'])

M['f4'] = dict(kind='fact', author='A.1', round=1,
  subtask="Does the effect of a 20% trend-following sleeve on a stock and bond portfolio depend on the benchmark mix, the bond series, or which leg funds it?",
  result=("Change in Sharpe / change in max drawdown from a 20% sleeve, monthly rebalanced. "
          "Gross backtest (AQR TSMOM, Jan 1985-May 2026, no fees or costs; CRSP stocks, 10y Treasury): 60/40 pro rata +0.268 / +10.1pp; 40/60 pro rata +0.294 / +8.9pp; 60/40 funded from stocks only +0.304 / +15.7pp; 60/40 funded from bonds only +0.201 / +2.1pp. "
          "Live net fund basket (17 US managed-futures funds, survivors, net of expenses, Sep 2010-Sep 2026): 60/40 pro rata +0.055 / +8.7pp; 40/60 pro rata +0.071 / +8.4pp; funded from stocks only +0.016 / +9.4pp; funded from bonds only +0.077 / +7.6pp. "
          "Same basket against investable index funds (Vanguard 500 and Vanguard Total Bond Market, net of their expenses): 60/40 pro rata +0.054 / +8.5pp; 40/60 +0.072 / +8.2pp; dropping 2022 from all series -0.020 / +2.7pp. "
          "The sign of every full-sample cell is the same across two mixes, two bond series and three funding rules; the size is not: in the backtest most of the drawdown reduction comes from cutting stocks (+15.7pp against +2.1pp), while in the 2010-2026 live record funding from bonds gives the larger Sharpe change because bonds had a Sharpe of -0.019 in that period. The live Sharpe gain stays negative without 2022 under both benchmarks."),
  rationale="Red-team item (c) of the brief. Computed by combine.py, sections A1, B1 and B2 of results.txt; data as in M000019.",
  refs=['M000019', 'file:groups/A/seat-1/combine.py'],
  evidence=dict(artifact=ART, command=CMD, quotes=[
      q('A1', 'funded from stocks only'), q('A1', 'funded from bonds only'), q('A1', 'FULL | base 40/60 | trend weight 20%'),
      q('B1', 'funded from stocks only'), q('B1', 'funded from bonds only'),
      q('B2', 'FULL | base 60/40 | trend weight 20% pro rata'), q('B2', 'FULL | base 40/60 | trend weight 20%'), q('B2', 'REDTEAM-A drop year 2022')]),
  tags=['benchmark', 'funding leg', 'red-team', '60/40', '40/60'])

dl = open('deadend_indices.txt', encoding='utf-8').read().splitlines()
def dq(sub):
    h = [l.strip() for l in dl if sub in l]; assert len(h) == 1, sub
    l = h[0]
    if len(l) > 300: l = l[:300]; l = l[:l.rfind(' ')]
    return l
M['d1'] = dict(kind='dead_end', author='A.1', round=1,
  subtask="Can the return history of a live net-of-fee CTA manager index (SG Trend Index, SG CTA Index, Barclay CTA Index) be obtained from public pages at a frequency that lets the stock/bond combination be computed?",
  result=("No, not from the pages tried on 2026-11-29. The Societe Generale index page publishes only month-to-date and year-to-date figures for the SG Trend Index (feed CTAT.xml) and directs readers to its Capital Consulting team to reference the index returns or obtain full data. The BarclayHedge index pages redirect to a vendor page with no return table. Web searches returned single calendar years in news items only, with two different figures for 2014. "
          "Consequence: no row of the group A table is computed from a manager index. The live net-of-fee row uses an equal-weight basket of public managed-futures mutual funds and ETFs instead, which starts in 2010, so the public live record available to this seat contains neither 2008 nor the 2000-2009 decade. The methodology document itself was obtained (M000020)."),
  rationale="M000020 is the methodology document that was available; this message records that the return series behind it was not. Evidence file lists each attempt.",
  refs=['M000020'],
  evidence=dict(artifact='groups/A/seat-1/deadend_indices.txt', quotes=[dq('To license this data commercially'), dq('<ytd>'), dq('Outcome:')]),
  tags=['SG Trend Index', 'Barclay CTA Index', 'data availability'])
for k, v in M.items():
    for f, lim in (('subtask', 300), ('result', 2400), ('rationale', 1500)):
        assert len(v[f]) <= lim, (k, f, len(v[f]))
    for x in v['evidence']['quotes']: assert 6 <= len(x) <= 300, (k, len(x))
    json.dump(v, open('msgs/%s.json' % k, 'w', encoding='utf-8'), indent=1)
    print(k, len(v['result']))
