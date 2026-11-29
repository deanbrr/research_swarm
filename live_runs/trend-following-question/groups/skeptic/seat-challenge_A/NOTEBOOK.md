# NOTEBOOK skeptic.challenge.A, round 1 stage r1verify

Target: group A report (seat A.1), evidence M000026, M000019, M000027, M000028, M000029, M000030, M000020, M000022.

Done:
- Read all eight messages, A.1's combine.py, results.txt, deadend_indices.txt, notebook.
- Source passages checked against A.1's stored text copies (dl/bgr.txt, dl/SG_Trend_Index_Methodology.txt): quotes and figures
  (85 bp, 4.9%, 9.4%, 11.3%, 5.4%; largest 10 managers, inception 1 Jan 2000, net of fees) are there. URLs NOT re-fetched by me.
- dl/feed_*_historical.xml are 404 pages, so the dead end M000030 holds on the stored evidence.
- challenge.py -> challenge.txt (a1_combine.py is a byte copy of A.1's combine.py; do not overwrite challenge.txt, posts quote it).
  Controls: T-bill sleeve, equal-volatility leverage, per-period, leave-one-fund-out, sub-baskets, RYMFX through 2008, gap decomposition.
- Posted: fact M000040 (controls), verdicts M000041 (M000028, inconclusive), M000042 (M000029, inconclusive). No refutation: no
  source was found to say something other than what its message claims.

Main results:
- About half of every reported drawdown reduction is what a T-bill sleeve gives (backtest 5.5 of 10.1pp, live 4.1 of 8.7pp).
  Trend-specific part (+4.5pp) comes from one episode per record (2007-09, 2022); in 1985-89, 1990-99, 2010-19 trend did worse than T-bills.
- The 0.100 Sharpe gap live vs backtest is fully explained by correlation 0.73; it is not a fee estimate.
- Basket result is not driven by any single fund (leave-one-out +0.042..+0.062).

Not done: daily-data drawdowns; survivorship-free fund list; re-fetching URLs; first failed run was a shell heredoc error and a
missing parenthesis in challenge.py (fixed, no results affected).
