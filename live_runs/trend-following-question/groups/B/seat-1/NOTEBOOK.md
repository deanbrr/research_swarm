# NOTEBOOK seat B.1, round 1 stage r1e1 (blind draft)

Board search at start: 0 hits (trend following / crowding; scout channel). Nothing to cite.

## Predictions written BEFORE reading evidence

Claim 1 (decline): the benefit of trend following has largely disappeared since about 2010.
- P1a: net-of-fee index (SG Trend, SG CTA, BarclayHedge CTA) annualised return and return/vol after 2010 are well below pre-2010, and close to zero.
- P1b: the gap is robust to moving the split to 2008, 2009, 2011, 2012 and to extending the sample to the latest published year.
- P1c: the post-2010 ten-year figure lies below the range of earlier rolling ten-year windows in long samples (if inside the range, "sampling variation" is not excluded).
- P1d: protection in equity drawdowns vanished too (test: 2018 Q4, 2020 Q1, 2022).
- What would change my mind: gap reverses with split moved or with 2021-2025 added -> "since 2010" is a window choice.

Claim 2 (crowding is the cause). If crowding is true:
- P2a: returns fall as strategy assets rise (negative AUM/performance relation over time).
- P2b: weaker results in the markets where trend followers are the largest share of volume; decline absent in markets where they are negligible.
- P2c: faster signal decay / lower autocorrelation at trend horizons, sharper reversals, rising costs/market impact.
- P2d: trend followers are a large share of futures open interest/volume.
Rivals and what distinguishes them:
- R1 smaller market moves: decline explained by size of asset price moves, present in ALL markets incl. those with negligible CTA share; trend "efficiency" given a move unchanged.
- R2 low collateral interest: decline in total return but not in excess return over T-bills; reverses when rates rise (post-2022).
- R3 fee drag: gross backtests do not decline, net indices do.
- R4 sampling variation: post-2010 Sharpe inside the distribution of earlier rolling 10y windows.

## Plan
E1 collect annual index returns (SG Trend / SG CTA / BarclayHedge) and compute split table -> splits.txt
E2 long-sample decade stats (Hurst-Ooi-Pedersen) -> placement
E3 Babu et al. on 2010s explanations; Baltas-Kosowski on capacity
E4 AUM series (BarclayHedge) vs performance; CFTC/BIS positioning

## Log
- Checkpoint (mid-stage). Files: splits.py -> splits.txt (split table, rolling windows, SG Trend derived segments, Hurst decade table).
  Downloads (each in own dir): dl_babu/babu_jpm.txt (Babu, Hoffman, Levine, Ooi, Schroeder, Stamelos, JPM March 2020 -
  NOTE the director's lead listed Pedersen as author; Pedersen is NOT an author), dl_focus/focus.txt (AQR Trend Following in Focus, Sep 2018),
  dl_meketa/meketa.txt (Meketa whitepaper Dec 2025), dl_misc/tf.txt (Hurst-Ooi-Pedersen 2014 version with decade table),
  dl_hurst/hurst.txt (JPM Fall 2017 version; Exhibit 1 is an image, not extractable), dl_web/*.txt (MoneyScience, Welton, Aussie Turtles, Cambridge Associates, AutumnGold).
- Dead ends so far: SG Trend full calendar-year table is not public (SG page: licensed data; only fragments in press);
  BarclayHedge index page redirects to ionanalytics (no table); Eurekahedge index page now redirects to With Intelligence (no table);
  idoc.pub copy of SG Trend monthly report is gone (domain for sale); alphaarchitect summary of Babu: HTTP 403; AQR 'Trend-Following: Why Now' PDF: 404.
- dl_sg/sg.txt (SG 'Keeping up with the trend-followers', May 2025) is on the open web but marked CONFIDENTIAL / institutional only: NOT used as evidence.
- AutumnGold AG indices: construction and fee basis undocumented; pre-2010 CAGR 13% vs SG Trend 9.2% (Jan 2000-Mar 2009) suggests upward bias early. Use as secondary.

## Close of stage r1e1 (2026-11-29)
Posted: sources M000010 (Babu et al. 2020), M000011 (AQR 2018), M000012 (Meketa Dec 2025), M000013 (Kurth et al. 2026), M000014 (Lemperiere et al. 2014);
facts M000015 (split table, AG indices), M000016 (SG Trend period + derived figures, 2022 exclusion), M000017 (placement against Hurst decades);
dead end M000018 (data gaps for claim 2 and for SG Trend annual table); conjectures M000024 (claim 1, 0.7) and M000025 (claim 2, 0.12).
No evaluations (run has no evaluator); no selection looks.

What held:
- Claim 1, standalone decline: present at every split 2008-2012 and with extension to 2025 (red-team a passed: not a window choice).
- Reverse-error check: SG Trend 2020-2025 6.9%/yr, 3.19%/yr without 2022 -> recovery is mostly one year; does not refute the decline.
What failed / contradicted:
- "Largely disappeared" as a portfolio benefit: 2022 +27.35% vs 60/40 -15.79%; not shown, and in-portfolio stats not computed.
- Claim 2 crowding: no prediction of crowding confirmed by any public source found (red-team b: crowding is not what the evidence supports).
Weak points to fix next:
- AG indices are undocumented (fees/construction/backfill). Need SG Trend or BarclayHedge monthly series (licensed) for vol, Sharpe, 60/40 combination by sub-period.
- All crowding sources are trend managers (AQR, CFM, Quantica). Need an independent source (CFTC TFF/COT by market, academic with no manager affiliation).
- Baltas & Kosowski not read. Cash-rate share of the gap not sized (need T-bill returns by decade).
- Quantica Dec 2022 (dl_quantica/q.txt): '<10% of directional open interest, <1% of directional volume since 2020 at $300bn' - read, not posted (manager marketing note).
- My wording in M000025 P2b calls equity-index and FX futures 'the deepest markets': that is my gloss; the paper says the split is by tick size, not liquidity.
Next step: stage 2 - read group/other seats, get a monthly trend series for in-portfolio before/after stats, size the cash-rate component.
