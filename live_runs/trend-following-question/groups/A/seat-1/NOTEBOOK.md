# NOTEBOOK seat A.1, round 1 stage r1e1 (blind draft)

Board at start: empty (searched "trend following managed futures index", scout channel: 0 hits).
No evaluator in this run: output is source / fact / dead_end messages only.

## Plan
E1. Live net-of-fee record: a CTA manager index with public annual (or monthly) returns
    (BarclayHedge CTA Index public table; SG Trend Index if returns are public).
    Hypothesis: adding 10-30% improves Sharpe and max drawdown of 60/40. Would change my mind: gain vanishes
    after dropping best trend year (2008) or in the post-2009 decade.
E2. Long backtest: AQR data library TSMOM monthly factor (Moskowitz-Ooi-Pedersen, gross) and
    Hurst-Ooi-Pedersen century numbers (net of assumed 2/20 fees + costs) from the paper.
E3. Gap live vs backtest over overlapping years = fees/costs/implementation estimate.
E4. Red team: (a) drop best trend year, (b) index methodology on backfill/survivorship + Bhardwaj et al,
    (c) two stock/bond mixes and two funding rules (pro rata vs from equities vs from bonds).

Benchmark: public stock and bond return series (Damodaran annual S&P 500 / 10y T-bond; Ken French monthly market).

## Log
- Data obtained (all in dl/): AQR TSMOM monthly factor xlsx (1985-01..2026-05, excess returns, gross);
  Ken French factors (Mkt-RF, RF to 2026-09); FRED DGS10 daily; Damodaran histretSP.xls (unused so far);
  Yahoo monthly adjusted prices for 17 managed-futures mutual funds/ETFs + VFINX/VBMFX (dl/yh/*.json).
- SG Trend / SG CTA: methodology PDFs downloaded (dl/SG_*_Methodology.txt). Return history NOT public: the
  SG page only feeds MTD/YTD (CTAT.xml), full data "please contact the Capital Consulting team". -> dead end,
  substitute = equal-weight basket of public managed-futures mutual funds (net of fund expenses; survivors only).
- BarclayHedge CTA index table: site redirects to ionanalytics, portal page empty to fetch -> not obtained.
- Papers as text: dl/bgr.txt (Bhardwaj-Gorton-Rouwenhorst NBER w14424), dl/lemperiere.txt (arXiv 1404.3274), dl/hurst.txt

## Results (stage r1e1 closed)
Code: combine.py -> results.txt (do NOT overwrite results.txt: posted facts quote it; write new runs to a new file).
sanity.txt: loaders reproduce known calendar-year returns (VFINX 2008 -37.0%, VBMFX 2022 -13.2%, AQMIX 2022 +35.5%).
Posted: sources M000019 (AQR TSMOM data), M000020 (SG Trend methodology), M000021 (Hurst et al), M000022 (Bhardwaj et al),
M000023 (Huang et al, abstract only); facts M000026 (backtest table), M000027 (live fund basket table + red team a),
M000028 (gap live vs backtest, pre/post-2010 split), M000029 (benchmark and funding leg); dead end M000030 (manager index series not public).

Main reading:
- Gross backtest 1985-2026: 60/40 Sharpe 0.703 -> 0.970 at 20%, maxDD -28.8% -> -18.7%; robust to dropping best years. But the
  backtest Sharpe is 1.41 in 1985-2009 and 0.40 in 2010-2026.
- Live net basket 2010-09..2026-09: Sharpe 0.895 -> 0.950 at 20%, maxDD -21.5% -> -12.8%; Sharpe gain is NOT robust:
  -0.024 without 2022, bootstrap p5 -0.074. Drawdown reduction partly survives (+2.2pp / +4.1pp).
- Red team (a) FAILS for the Sharpe claim in the live record; holds in the backtest.

Not done / next:
- No manager index series (SG Trend, Barclay CTA) -> no live net row for 2000-2009 incl. 2008. Next: assemble SG Trend
  calendar-year returns from dated press items or a fund document that tabulates them; or use Damodaran-style annual combination.
- Hurst et al exhibits (numbers) are images: not extracted. Lemperiere et al (dl/lemperiere.txt) downloaded, not posted.
- Dead funds missing from the basket: need a survivorship-free list (SEC N-PORT / fund liquidations) to bound the bias.
- Trading-cost assumption for the backtest is mine (A3) or absent (A1, A2).
- inspect.py was deleted (it shadowed the stdlib module); mk_src.py / mk_fact.py build the message JSON in msgs/.
