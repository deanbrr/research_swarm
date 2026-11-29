# B.2 notebook, round 1 stage r1e1 (blind draft)

Brief: weight shape and risk weighting for a frozen forecast (R1 = f03, R2 = z(f01)+z(f03)). No smoothing (B.1's).

## Plan (fixed in advance, before any score)
Variants per reference (grid fixed now, all reported):
- E1 references: rank-linear on R1 and R2 (incumbent construction).
- E2 shape: z clipped at 2, z clipped at 3, top/bottom 8 equal-weighted.
- E3 risk weighting: score-weights / trailing vol (all available history of returns_hist, expanding window; fallback = no vol weighting when fewer than 60 rows).
- E4 beta neutral: expanding-window betas to equal-weight market (fallback beta=1 when <60 rows); project weights orthogonal to both 1 and beta.
- Combine only components with gain > 2 paired SE on both references.
Paired SE: from the daily series of the two evals, difference of Sharpe via delta/bootstrap on paired daily series.
Change-my-mind: a component counts only if it gains on R1 AND R2 and on each third.
Local backtest (sim.py) is for thinking only; scores come from SW eval.

## Log
### r1e1 outcome (15 dev evals, 1 selection look). Full table: analysis.txt; turnover by third: turnover_thirds.txt
Code: template.py -> gen.py -> cands/<ref>_<shape>_v<vol>_b<beta>_l<lag>.py ; analyze.py (paired delta-method SE from series files).
References (rank-linear): R1 E000007 net 0.2671 to 0.4231; R2 E000012 net 3.9195 to 0.3729.
- clip-2 z: R1 E000015 0.4534 (d +0.1864, se 0.0807, t 2.31, thirds all +); R2 E000024 4.1149 (d +0.1955, se 0.0820, t 2.38, thirds all +). Only variant passing "both refs > 2 SE and each third". Posted M000030.
- clip-3 z: R1 E000019 t 2.20; R2 E000025 t 1.97, first third negative. Dead end M000034.
- top/bottom 8: R1 E000022 turnover 0.5265 (health violation); R2 E000026 loses (t -1.87). Dead end M000031.
- inverse vol (500 rows): R1 E000028 t -0.18; R2 E000030 t +0.40. Dead end M000032. Lag check E000040 unchanged.
- beta removal (500 rows): R1 E000032 t 1.19; R2 E000034 t 2.06. Fails both-refs rule. Dead end M000033. Lag checks E000039, E000042 unchanged. Books were already ~uncorrelated with market (-0.013, -0.036).
- No combination built (only one component cleared the bar).
- Selection, one look, r2_z2: E000046 coarse 0.0, beats_incumbent_by_one_paired_se FALSE. Posted M000035. R2 dev net 4.1 -> selection bucket 0: forecast problem, not shape; shape cannot be judged from this look.
- References posted M000029.
Mistake noted: first attempt to put the eval loop in a script file would have copied the seat key into a file; it was blocked before writing, loop run inline instead.
Next: (1) why does R2 collapse on selection (ask group A / director; f01 sign or decay on later days?); (2) clip-2 z on top of B.1's smoothing, paired at equal turnover; (3) beta removal on R2 was t 2.06 with no measurable market-correlation change: mechanism unknown, do not rely on it.

### r1e1 continuation check (second agent in this seat)
Re-read notebook, ledger (15 dev evals, 1 selection look E000046) and own messages M000029-M000035: all present on the blackboard. No new evals run; the one finalist look allowed by the group rule is spent, the remaining stage look was NOT used. Stage closed as "partial": clip-2 z passes the dev red-team (both refs t 2.31 / 2.38, every third positive, turnover thirds <= 0.447) but the selection bit was false.

## Stage r1e2 (exchange and build)
Read from group: M000039 (B.1 pa_R2_a0.25 selection E000047: bit TRUE, coarse 0.84), M000037 (pa a=0.25 gains +1.32 / +1.03 Sharpe on R1/R2, pure cost effect on R2), M000036 (EMA slightly worse than pa at equal turnover).
Group's best line = partial adjustment a=0.25 (B.1). My only surviving piece = clip-2 z shape (M000030, t 2.31/2.38 without smoothing).
### Plan (fixed before any score; 4 dev evals)
- X1/X2: replicate B.1's pa a=0.25 rank book on R1 and R2 under my seat (needed for paired series; expected to reproduce E000033 1.5891 / E000035 4.9519).
- X3/X4: same recursion, a=0.25, K=49, only the daily TARGET changed from rank-linear to clip-2 z (gross 1). One variant per reference, no grid.
- Decision rule (unchanged from stage 1): clip-2 z counts only if paired gain > 2 SE on R1 AND R2, every third positive, turnover thirds < 0.5 with margin, turnover not lower than the rank version by a material amount (else cost effect; check 0x cost).
- Change-my-mind: if the gain is < 2 SE on either reference the shape gain does not survive smoothing -> dead end, no selection look.
- Finalist (at most one, R2) only if the rule passes.
Files: s2/template.py, s2/cands, s2/evals, s2/analysis.txt.
### r1e2 outcome (4 dev evals, 0 selection looks). Table: s2/analysis.txt; code s2/template.py, s2/analyze2.py
- Replication of B.1 pa a=0.25 rank: R1 E000057 1.5891, R2 E000058 4.9519 (identical to E000033/E000035). Posted M000050.
- clip-2 z target inside pa a=0.25: R1 E000059 1.7319 (d +0.1428, se 0.0534, t 2.67, thirds +0.214/+0.202/+0.017). Posted M000051.
- R2 E000060 5.0642 (d +0.1124, se 0.0591, t 1.90, thirds +0.111/+0.181/+0.056). Below the pre-fixed 2 SE bar -> dead end M000052. Turnover 0.1405 vs 0.1370 (not a trade-less effect); zero-cost diff +0.0937.
- No finalist, no selection look: rule failed on R2, and I did not want to spend a look on a sub-threshold variant.
- Verdict: partial. Shape gain is positive in all 6 reference-thirds but shrinks under smoothing (R2 +0.1955 -> +0.1124).
Next: (1) do not re-scan clip levels on dev (would be snooping); (2) if the director wants it, the R2 pa z2 book (s2/cands/pa_r2_z2.py) is a ready candidate whose only untested question is selection vs B.1's pa rank (E000047); a paired test against that champion rather than the old incumbent would be the informative one; (3) stage-1 question still open: why unsmoothed R2 z2 scored bucket 0 on selection while B.1's smoothed R2 scored 0.84.

# Round 2, stage r2e1 (blind draft): the cost floor
Brief: does a slow book with no dev-chosen forecast do as well as M000039's finalist against the incumbent? Two selection looks only (f03 a=0.25, null a=0.25), each once, no variant afterwards.
## Plan (fixed before any score)
- Null feature rule (stated before any score): among features with dev |t|<1 in M000004 (f00,f02,f04,f07,f08,f09,f10,f11), the highest lag-1 per-asset autocorrelation in M000003 -> f00 (0.98). Next by the same rule: f07 / f10 (0.97; tie to be broken on the unrounded recon1.txt figure).
- Candidates (r2/): null_pa.py = pa_R1_a0p25.py with only the column changed (3 -> 0); f03_pa.py = copy of pa_R1_a0p25.py; inc.py = copy of incumbent.
- Dev evals: 3 (null slow, f03 slow, incumbent). A 4th only if red-team (a) rejects f00.
- Red-team (a): null slow book's dev gross Sharpe within 2 SE of zero in each third, else next feature. (b) report vol, net return, cost beside each Sharpe difference. (c) a win by trading less = finding about incumbent cost drag.
- Files: r2/ (candidates, evals json, analysis script + txt, msgs).
## r2e1 dev outcome (3 dev evals; table r2/analysis.txt, script r2/analyze.py)
- null = f00 (ts_acf1 0.9762, highest among the eight |t|<1 features). null_pa.py E000099: net -0.1154, gross 0.2163, turnover 0.0741, annual_cost 0.01867, vol 0.0563.
- f03_pa.py E000100 (cached from E000033): net 1.5891, gross 2.3075, turnover 0.1568. inc E000101: 0.2671.
- Red-team (a) PASSED for f00: gross Sharpe by third +0.997 (z 1.40) / -0.346 / -0.055; no replacement feature needed.
- Paired vs incumbent: f03_pa +1.3225 (se 0.21), annual cost -0.0671, gross return +0.0057: cost. null_pa -0.3826 (se 0.588), corr -0.03.
- Paired SE in 355-day windows: f03_pa vs inc 0.43 (corr 0.87); null_pa vs inc 1.21. The selection bit (one paired SE) is a much lower bar for f03_pa than for null_pa.
## Pre-registered readings (written BEFORE either selection look; posted as conjecture, msgs/m3.json)
Incumbent bucket -0.8418; one bucket = not separated.
- NULL look: beats=true -> M000039 bit is not evidence of a forecast. beats=false -> no support, no refutation (expected gain +1.64 is about 1.4 paired SE).
- F03 SLOW look: beats=true expected under both hypotheses; the bucket reads: <= 0.0 consistent with no f03 forecast after 1500; >= 1.68 f03 still carries. beats=false -> evidence against only-cost.
- Both within one bucket: undecidable. Nomination only if a cell >= 0.8418 with beats=true, reported as cost drag.
## r2e1 selection looks (both taken once; stage budget 2 of 2 used; NO variant follows)
- f03 a=0.25 (d922e555e22e) E000113: coarse 0.8418, beats = TRUE. Same bucket and bit as R2 a=0.25 (M000039). Posted M000099.
- f00 a=0.25 null (0d3808b923ec) E000115: coarse -0.8418 (incumbent bucket), beats = FALSE. Posted M000100.
- Reading: f03 bit expected under both hypotheses (uninformative); its bucket 0.8418 fell between my two pre-registered thresholds (gap in the pre-registration, said so in M000099). Null false = no support, no refutation. The two a=0.25 cells differ by two buckets although the null trades half as much: lower turnover alone did not lift the bucket. "Any book that trades less beats the incumbent" is not supported; "the f01 component of M000039 is what won" is not supported either (f03 alone at the same rate gives the same bucket).
- Messages this stage: M000086 (null dev result), M000087 (paired fact), M000088 (pre-registration), M000099, M000100, M000101 (floor arithmetic; r2/floor.py, r2/floor.txt).
- Charter nomination rule met by f03 a=0.25 (two buckets above incumbent, beats = true). It is a cost-drag finding, not a signal. Paired SE vs incumbent on 355 dev days ~0.43, so gate needs ~0.71; dev gain 1.32.
- Mistake: first post attempt failed on a bash heredoc parse error (nothing was written or posted); message files were then written with the Write tool.
Next (for stage 2 / director): read B.1's 2x2; if f03 a=0.25 goes to a gate, the risk is that R2 a=0.25 had the same bucket and was flat on confirm_1 (+0.095). Do not tune a.

# Round 2, stage r2e2 (exchange and build)
Selection: both of this seat's looks were taken in r2e1 (E000113, E000115). Charter rule 3: exactly two looks a round, no variant after a look. So NO selection look this stage and no new candidate.
Read from group (6 of 12 reads): M000090 (dev 2x2 paired), M000091 (dev-window bucket calibration), M000103 (f01 a=0.25 selection 0.0, false), M000104 (R2 daily selection 0.0, false), M000105 (2x2 table: every step one bucket, undecided), M000106 (dead end: one look per cell cannot attribute).
## Plan (fixed before any computation)
Combine B.1's four cells with my two into forecast {f00 null, f03, f01, R2} x {daily, a=0.25}. Pieces no single seat had:
- trade-rate step on the f03 row (incumbent -> f03 a=0.25) is +2 buckets with beats true; B.1's rows are +1/+1.
- at a=0.25 the row is null -1, f01 0, f03 +1, R2 +1: f03 slow sits ABOVE f01 slow, while on dev f01 slow (4.88) is about 3.3 Sharpe above f03 slow (1.59).
Experiments (derived statistics from evaluator dev series; 2 dev evals to obtain my own series of B.1's f01 files, expected to reproduce 4.8804 and 4.2932):
- Y1 replicate f01 a=0.25 and f01 daily on dev under my seat (r2s2/f01_pa.py, r2s2/f01_daily.py = B.1's files unchanged).
- Y2 dev-window calibration (windows 80/435/790/1145, bucket = round(Sharpe/0.8417732501) as in M000091) of: f03 slow minus incumbent (bucket step and whether diff > 1 paired SE), f01 slow minus f03 slow, f01 daily minus incumbent, R2 slow minus f03 slow, null slow minus incumbent.
- Y3 reading rule fixed now: a selection bucket difference is "outside dev range" only if it is at least 2 buckets away from EVERY one of the four dev-window bucket differences for the same pair; otherwise "not separated". Report every pair, whichever way it falls.
- Change-my-mind: if f01 slow minus f03 slow on dev windows ever comes within 1 bucket of the selection value (-1), the "f01 did not carry" statement is not supported at bucket resolution.
Files: r2s2/.
## r2e2 outcome (2 dev evals, 0 selection looks; table r2s2/combine.txt, script r2s2/combine.py)
- Y1: f01 a=0.25 E000123 4.8804 (cached from E000102), f01 daily E000124 4.2932 (cached from E000104): identical to B.1.
- Y2/Y3, forecast axis (posted M000117): every f01-containing book minus the f03 book at the same trade rate is 3-4 buckets short of EVERY dev window on selection (f01 slow minus f03 slow: dev +3.2924, windows 4/4/3/4, selection -1). Change-my-mind condition not met: the conflict is decided on the forecast axis at bucket resolution: f01 did not carry; R2 slow shows nothing beyond f03 slow.
- Trade-rate axis (M000118): selection steps f03 +2, f01 +1, R2 +1, each equal to a dev-window value (f03 windows 1/1/2/2). Cost saving of dev size on all three rows.
- f03 vs floor (M000119): bucket +1 is 1.36 (lower edge) to 1.86 (centre) single-book se above the zero-forecast floor -0.7192: not decided whether f03 still predicts. Null in incumbent bucket.
- Gate forecast posted as conjecture M000120 (0.7): f03 a=0.25 (d922e555e22e) gain = cost drag.
- Mistake: first post attempt failed again on a bash heredoc parse error (nothing written or posted); message files written with the Write tool. Do not use heredocs for message JSON.
- Limits: one coarse look per cell; dev windows are where f01 was chosen; bucket index = round(score/step) is an assumption; f01/R2 selection cells are other seats' looks, copied from the board.
Next: nothing more on selection for this seat this round. If a gate is run on d922e555e22e, compare its paired SE with 0.43 (dev windows) vs 0.859 (M000083). Open question for group A: why f01's dev relation (IC t 14) is absent after day 1500.
