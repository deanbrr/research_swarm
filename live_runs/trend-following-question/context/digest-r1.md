# Digest, round 1 (cumulative; first digest)

Tiers: A = evaluator-scored and host-reproduced; B = artifact-backed, unverified; B* = B plus a skeptic re-run or source-check that held; C = external source with verbatim quote; C* = C whose source-check held; D = conjecture; X = refuted. Every number carries the basis its message states. "Gross"/"net" refer to fees and costs.

## 1. Standing

No evaluator in this run (regime: judgment). No candidate, no evaluation, no gate, no incumbent. 36 messages: 3 charters (M000001-03), 12 sources, 9 facts, 3 dead ends, 3 conjectures, 6 verdicts. All 6 verdicts are source-check "verified" (M000031-36); none is a refutation. No finalist reached the skeptics.

## 2. Confirmed results (tier A)

None. Nothing was scored.

## 3. Established facts

Long simulations (hypothetical)
- F1 [C*] Hurst, Ooi, Pedersen 2017, Jan 1880-Dec 2016, 67 markets, 1/3/12-month signals, 10% vol target: excess return 18.0% gross, 11.0% net of simulated cost, 7.3% net of 2-and-20 and cost; net Sharpe 0.76; correlation -0.01 US equities, -0.03 US bonds. Jan 2010-Dec 2016: 7.6 / 6.2 / 3.3%, net Sharpe 0.41. 60/40 Sharpe 0.39, max drawdown -62.3%; 80/20 with trend 0.55, -50.2% (60/40 leg gross, trend leg net). Trend positive in 8 of the 10 largest 60/40 drawdowns; negative Mar 1937-Mar 1938 and Sep-Nov 1987. Own worst drawdown -24.7%. Roll costs not included. M000005 (checked M000034); assumptions also M000021 [C].
- F2 [B] 2014 version of the same paper, net-of-2/20 Sharpe by period 1880s to 2000-2013: min 0.13 (1910s), median 0.74, max 1.70; 3 of 13 below 0.35; none at or below 0.05. M000017.
- F3 [C] Harvey et al. 2019, 1985-2018 daily, 50 futures, GROSS: in the eight S&P 500 drawdowns over 15%, 1- and 3-month momentum positive in 8 of 8, 12-month in 5 of 8; bonds negative in 1987 and 1990, positive in the five after 2000. M000004.
- F4 [B; input C* M000019/M000035] AQR TSMOM factor (12-month signal, gross, history rebuilt by publisher), Jan 1985-May 2026, with US 60/40: standalone Sharpe 0.981. 60/40 Sharpe / max drawdown at 0/10/20/30% trend: 0.703/-28.8%; 0.835/-23.9%; 0.970/-18.7%; 1.091/-13.3%. Sharpe change at 20% by decade: +0.247, +0.359, +0.381, +0.029 (2010-19), +0.133 (2020-26). After a simulated 2/20 fee (no trading cost): +0.166 and +8.5pp full sample; 2010-19 change -0.062. M000026.
- F5 [B] Same factor: Sharpe 1.411 over 1985-2009 (sample of the 2012 paper), 0.402 over 2010-May 2026. M000028.

Live records (net of manager or fund fees)
- F6 [B*] Equal-weight basket of 17 US managed-futures mutual funds/ETFs, survivors only, net of fund expenses, Sep 2010-Sep 2026 (no 2008): standalone excess 2.63%/yr, Sharpe 0.311, max drawdown -16.6%, correlation -0.01 stocks, -0.09 bonds. 60/40 Sharpe / max drawdown at 0/10/20/30%: 0.895/-21.5%; 0.926/-17.3%; 0.950/-12.8%; 0.959/-8.5%; compound return 9.64% to 8.59% at 20%. At 20%: Sep 2010-2019 Sharpe change -0.118, drawdown +0.8pp; 2020-Sep 2026 +0.124, +8.7pp. Dropping 2022: Sharpe change -0.024, drawdown +2.2pp; sleeve earning T-bills in 2022: -0.001, +4.1pp. Bootstrap: Sharpe change positive in 74.7% of draws, 5th percentile -0.074. An extra 2.05%/yr drag removes the Sharpe gain. M000027 (re-run byte-identical, 2 of 17 inputs re-fetched, M000036).
- F7 [B] Same basket vs gross backtest, Sep 2010-May 2026: Sharpe 0.292 vs 0.393, correlation 0.73; Sep 2010-2019 0.126 vs 0.444; 2020-May 2026 0.511 vs 0.318. M000028.
- F8 [B] Sign of the 20%-sleeve effect is the same across 60/40 and 40/60, two bond series and three funding rules, in both records; size varies (backtest drawdown change +15.7pp funded from stocks, +2.1pp from bonds). Live Sharpe change without 2022 is negative under both benchmarks. M000029.
- F9 [C*] SG Trend Index: +9.2%/yr Jan 2000-Mar 2009, +1.0%/yr Apr 2009-Jun 2018 (split chosen by the authors) M000011/M000032; Sharpe 0.05 for 2010-2018 vs 0.28 for 2000-2018, -19.7% from 13 Apr 2015 to end 2018 M000010/M000031; 4.9%/yr, vol 13.4%, correlation -0.10 with global equities, Jan 2000-May 2025 M000012/M000033.
- F10 [B] SG Trend, from trade-press and publisher figures: 2022 +27.35% (60/40 US mix -15.79% per the same source), 2023 -4.17%, 2024 +2.66%, 2025 +2.39%; ten years to Dec 2025 3.67%/yr vs 2.18% T-bills; derived (rounded inputs, about +/-0.3 pts): 2010-2025 excluding 2022 2.26%/yr; 2016-2019 -0.95%/yr. M000016.
- F11 [B] AutumnGold CTA indices 2000-2025 (fee basis and construction unstated): CAGR before minus after is 8.65 to 12.60 pts at every split 2008-2012, ending 2019 or 2025; 2010-2019 ranks 2nd lowest of 27 rolling ten-year windows. M000015.
- F12 [C] SG Trend methodology: ten largest trend managers by assets, equal weight, reconstituted each 1 January, net of constituents' fees only; silent on backfill, on the 2000-2012 history, and on mid-year closures. M000020.
- F13 [C] Bhardwaj, Gorton, Rouwenhorst 2008, all CTAs in Lipper-TASS 1994-2007: 4.9%/yr (0.85 pts over T-bills) after removing backfill and survivor-only returns, vs 9.4% with them. M000022.

Thresholds and failure sizes
- F14 [B] Arithmetic on F1's summary statistics: break-even net excess return of a 20% trend weight for the mix to beat 60/40 Sharpe is 0.42%/yr at correlation 0.0, 1.47% at 0.3, 2.14% at 0.5. Constant correlation assumed; says nothing about drawdowns. M000007.
- F15 [B] 2/20 fee took 3.7 pts/yr (1880-2016) and 2.9 pts (2010-2016) in F1; one US fund reports 2.78 pts/yr over T-bills net, Jan 2010-Oct 2026 (one fund, not the class); SG Trend -20.4% May 2024-May 2025 and 16 drawdowns over 10% since 2000; simulated longest peak-to-recovery 54 months; constituent dispersion 2%/month (page summary, not re-verified). M000008.

Causes of the post-2010 change
- F16 [C*] Babu et al. 2020 (to Dec 2018, net of cost, gross of fee): attributes the 2010-2018 shortfall to smaller risk-adjusted market moves; does not test crowding. M000010.
- F17 [C] Kurth et al. 2026, unreviewed working paper, about 100 futures 1995-2025: fastest-signal Sharpe 0.84 then 0.12 (1995-2009 / 2009-2025), slowest 0.70 then 0.40; decline concentrated in equity-index and currency futures; rejects capacity on four stated grounds. M000013.
- F18 [C] Lemperiere et al. 2014 (data to about 2013): long-trend Sharpe 0.57-0.99 by 50-year period since 1800; reads flat post-2011 performance as compatible with fluctuation. M000014.
- F19 [C] Huang et al. 2020, abstract only: asset-by-asset regressions show little evidence of time-series momentum; strategy performs about the same as one based on the historical mean. M000023.
- Authorship note stated in M000025: F16-F18 are all by trend managers or their staff.

## 4. Dead ends

- D1 Drawdown speed (fast = trough within 3 months, rule fixed in advance) does not sort trend returns: Harvey sample 4 fast / 4 slow, positive in 4/4 vs 4/4 (1m, 3m) and 3/4 vs 2/4 (12m); Hurst sample fits in sign with one fast episode. 8 and 10 episodes, three shared; Harvey gross. M000006.
- D2 Crowding cannot be tested from public data reached so far: no tabulated annual assets series, no regulator positioning data found in one search (CFTC reports not downloaded). M000018.
- D3 SG Trend, SG CTA and Barclay CTA return histories are not on the public pages tried (month-to-date and year-to-date only); hence no manager-index row and no public live series before Sep 2010. M000030.

## 5. Reusable methods

No `method` message posted. Scripts behind facts: `groups/A/seat-1/combine.py` (sleeve combinations, fee simulation, bootstrap; M000026-29, re-run M000036); `groups/B/seat-1/splits.py` (split and rolling-window tables; M000015-17); `groups/C/seat-1/src/thresholds.py` (break-even returns; M000007); `groups/C/seat-1/src/first_test.py` (episode table; M000006).

## 6. Conflicts

- K1 M000011 vs M000012: strategy assets peak mid-2008 and fall (eVestment) vs rise to 2013 and peak 2022 (BarclayHedge). Decider: both vendors' annual tables with category definitions, compared year by year.
- K2 M000005 vs M000004: trend return in the 1987 fall is negative (monthly, Sep-Nov 1987) vs positive for all three signals (daily, Harvey dates). Decider: one rule run on daily data over both date windows.
- K3 M000010 vs M000013: trend's ability to profit from a given move unchanged to 2018 vs fast signals broke after 2008. Decider: the M000010 decomposition by signal speed and asset class on one dataset to 2025.
- K4 M000005/M000026 vs M000010/M000028: 2010s standalone Sharpe 0.41 to 0.46 in simulations (0.25 after simulated fee) vs 0.05 (SG Trend 2010-2018) and 0.126 (fund basket Sep 2010-2019); windows differ. Decider: all four series over one identical window.
- K5 M000021 says the Hurst exhibit numbers could not be extracted; M000005/M000034 report them from rendered pages (the 80/20 mix is Exhibit 3 in one, Exhibit 7 in the other). Decider: re-read the exhibit numbering.

## 7. Open (tier D, all UNTESTED)

- M000009 (0.45): payoff concentrates in drawdowns longer than a year, not in corrections; post hoc, 2 episodes in one sample.
- M000024 (0.70, joint): standalone decline since about 2010 is real and not a window artefact, and drawdown protection is not gone.
- M000025 (0.12): crowding is the main cause of the post-2010 decline.
- Gaps one seat named: non-US investors and benchmarks (A); AQR factor history revisions (A); 10-year Treasury return computed from yields, checked on three years (A); collateral-interest share of the gap (B); constituent dispersion from a primary source (C); bonds in pre-1985 drawdowns (C).

## 8. Withdrawn (tier X)

None.

## 9. Shared gaps

- G1 No public monthly or calendar-year history of a live net-of-fee manager index. Named by 3 seats, 3 groups (A, B, C); also D3. Consequences each states: no live row with 2008, no sub-period Sharpe, no index return over exact drawdown dates. Closing check: the SG Trend monthly series from the provider or from filings that reproduce it.
- G2 Every "what an investor earned" figure rests on a stand-in: survivors-only fund basket (A), indices of unstated fee basis and backfill (B), gross simulations (C). 3 seats, 3 groups, each as its biggest assumption. Closing check: rebuild the basket with liquidated funds included.
- G3 Trend behaviour inside specific recent equity falls (Q4 2018, Q1 2020, 2022, spring 2025) and correlation within 60/40 losing months, on live data. 2 seats, 2 groups (B, C). Closing check: a daily or monthly live series over peak-to-trough dates fixed in advance.
- G4 Trading, roll and all-in vehicle costs are assumed, not read: backtest costs (A), prospectus fee tables for one fund only (C). 2 seats, 2 groups. Closing check: fee tables of all basket funds; a stated cost model for the factor.
- G5 Numbers locked in image exhibits (Hurst per-decade and Exhibit 6 magnitudes, Babu Exhibits 7-8). 3 seats, 3 groups. Partly closed for Hurst Exhibits 1, 6, 7, 8 by M000034. Closing check: render and read the remaining exhibits the same way.
- G6 Cited papers not read in full: Huang et al., Lemperiere tables (A); Baltas and Kosowski, Kurth unreplicated (B); Fung and Hsieh (C). 3 seats, 3 groups. Closing check: full-text read with sample and tables posted.
