# NOTEBOOK, seat C.1, round 1 stage r1e1 (blind draft)

Date written: 2026-11-29. No evaluator in this run: evidence = source messages + fact messages backed by text artifacts here.

## Rules fixed BEFORE collecting any episode data (do not edit after this point)

R1. Speed rule. A drawdown is FAST if its peak-to-trough length is 3 calendar months or less
    (about 63 trading days; for monthly data, 3 or fewer month-ends from peak to trough).
    It is SLOW if longer than 3 months. Where a source gives only its own length, I use the source's dates.
R2. Outcome. "Trend helped" in an episode = the trend-following return over the same peak-to-trough
    dates is > 0. Secondary: the size of the return.
R3. First test passes if (a) the share of episodes with trend return > 0 is higher among SLOW than among
    FAST episodes AND (b) the mean trend return in SLOW exceeds the mean in FAST. It fails if fast and slow
    look alike (difference in share < 20 percentage points, or sign reversed).
R4. Bond rule. "Bonds offset" = government bond return over the window > 0; "bonds fell too" = < 0.
R5. Red team. Whatever sample suggests the pattern, apply R1-R3 unchanged to a different source or an
    earlier period, and report counts that fit / do not fit. With < 10 episodes say so.

Honesty note (remembered history): I already know from general knowledge that trend indices rose in 2008 and 2022
and were roughly flat to down in Feb 2018 and mixed in Feb-Mar 2020. So the 3-month threshold is not chosen blind
to the recent sample; the red-team sample must therefore be the one that carries weight.

## Plan
E1. First test: published episode tables (Man/Harvey et al. "Best Strategies for the Worst of Times";
    AQR "Century of Evidence"; SG Trend index) -> table of episodes, length, trend return. Would change my mind:
    fast episodes show trend returns as positive as slow ones.
E2. Bonds in each episode (same sources).
E3. Threshold arithmetic: minimum net return for an addition to raise Sharpe = rho * SR_portfolio * vol_trend
    (standard result); fee at which stated gross falls below. Script -> thresholds.txt.
E4. Price failure modes: fund expense ratios, dispersion, longest flat stretch (SG Trend 2009-2013 / 2015-2020?).
E5. Red team: apply R1-R3 to the earlier/different-source sample.

## Log
- Downloaded primary PDFs to dl/ (Harvey et al. JPM July 2019 from people.duke.edu; Hurst-Ooi-Pedersen JPM Fall 2017 from fairmodel.econ.yale.edu). Tables are images: rendered with src/render.py (pymupdf) and read by eye; text via pdftotext.
- Harvey Exhibit 2 transcribed (8 S&P500 >15% drawdowns 1985-2018, with weekday counts, bonds, 1m/3m/12m momentum). Hurst Exhibit 6 is a bar chart: signs and dates readable, magnitudes only approximate.
- First look: in Harvey, 1m and 3m momentum are positive in all 8 (no sorting by speed); 12m is negative in EuroI(50d), EuroII(111d), 2018Q4(67d). Looks like FAIL of R3 in the sample that has several fast episodes. Hurst: only 1 fast episode (1987).

## Close of stage r1e1 (2026-11-29)
Posted: M000004 (source, Harvey et al. 2019), M000005 (source, Hurst-Ooi-Pedersen 2017), M000006 (dead_end, first test),
M000007 (fact, thresholds), M000008 (fact, failure modes), M000009 (conjecture, conditional answer and falsifiers).
No evaluations, no selection looks (run has no evaluator).

Outcome of E1 / E5 (first test and red team): the 3-month speed rule is NOT supported. Sample H (Harvey, 4 fast / 4 slow):
1m and 3m momentum positive in all 8; 12m positive 3 of 4 fast, 2 of 4 slow. Passes only for my own blend, by one episode at -0.3%.
Sample A (Hurst): slow 8 of 9, fast 0 of 1 (one fast episode, and sample H gives 1987 the opposite sign). Files: first_test.txt, src/first_test.py.
Per the charter stop rule I posted the dead end. I still ran E3 and E4 because they do not depend on the speed idea
(thresholds.txt, failure_modes.txt); the bond split is in first_test.txt (n=2 with bonds negative, both pre-2000).

Post hoc, NOT tested: payoff seems to sort on drawdown length > 1 year (2 episodes in H). Needs a rule fixed in advance and a
sample not yet looked at (e.g. non-US equity drawdowns, or the equity-only bear markets of the 1880-2016 simulation).

Not checked / weak points:
- Hurst Exhibit 6 magnitudes are chart readings; signs and dates only were used.
- Post-2018 episodes (2020, 2022, 2025) use calendar-month or calendar-year index returns from trade press, not peak-to-trough windows;
  S&P peak/trough dates for those episodes are from memory, unsourced.
- CFM dispersion figures come from a page-summarising fetch, not checked against raw HTML. No best-vs-worst fund spread found.
- Fund costs: one fund page only; no prospectus fee table read; ETF expense ratios from search summaries only.
- Fung and Hsieh (2001) lead not opened. Stock-bond/inflation: only the Fed note of 16 Oct 2026 was read (via raw HTML for two quotes).
- Downloads are in dl/ (PDFs, rendered PNGs, dl/web/*.html). Scripts in src/. Message JSON in msgs/.

Next: fix a length rule (e.g. > 12 months) in advance and test it on episodes outside both samples; get SG Trend monthly series from the
provider to match windows; read two or three prospectus fee tables.
