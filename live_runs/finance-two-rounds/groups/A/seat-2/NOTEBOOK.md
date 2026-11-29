# Seat A.2 notebook

## Round 1, stage r1e1 (blind draft): f05 burst tilt on an f01 base book

Plan (fixed before any evaluator score):
- E1 references: incumbent (f03 rank book) and f01 rank book on dev.
- E2 burst detector: cross-sectional std of today's f05 row > 2.0 (middle of the empty 1.5-3 gap). Fact to post: flagged count.
- E3 burst tilt: on flagged days weights = normalise((1-k)*rankbook(f01) + k*rankbook(f05)) to gross 1; other days f01 book. k fixed in advance at 0.25, 0.5, 1.0.
- E4 every-day tilt k=0.1 (same mix, all days). Expect costs to eat it.
- Red team: (a) thirds paired vs f01, (b) top-5-day share of gain, (c) threshold relative to trailing median of past days, (d) yesterday's f05 -> gain must vanish.
Would change my mind: paired gain vs f01 under 2 SE, or concentrated in one third, or lagged version keeps the gain.

Local exploration (explore.py -> explore.txt; own arithmetic, NOT evaluator scores, mix not renormalised to gross 1 there):
- 84 days with f05 cs-std > 3 (min 7.148); 0 in [1.5,3]; max of rest 1.355. Per third 29/26/29.
- Relative detector (>4x trailing-250 median, past days only) flags the same 84 days.

### Outcomes (evaluator; details in summary.txt, per-eval JSON in ev_*.json, generator gen.py)
- E000006 incumbent dev 0.2671; E000009 f01 book 4.2932, turnover 0.30167.
- Burst tilt (flag: f05 cs-std > 2.0, mix renormalised to gross 1): k=0.25 E000011 4.6351; k=0.5 E000014 4.8910 turnover 0.35681; k=1.0 E000016 4.7932 turnover 0.41081.
- Every-day k=0.1 E000018 4.4352, paired +0.278 bp (t 2.71), worse than base at 2x cost.
- Red team on k=0.5: thirds +1.449/+1.657/+1.479 bp (se ~0.44); best-5 share 18.4%; relative threshold E000020 identical series; lag-1 control E000023 4.0112, paired -0.512 bp (t -3.07). All passed.
- SELECTION (one look, E000038, relative-threshold k=0.5): coarse 0.0, beats_incumbent_by_one_paired_se FALSE. Dev 4.89 did not carry over. Did NOT retune. One look left unused.
- Posted: M000012 (f01 ref), M000013 (detector fact), M000014 (burst tilt), M000015 (every-day tilt), M000016 (red team), M000024 (selection result).

### Next (for whoever continues this seat)
- The open question is which part broke out of sample: f01 base, f05 tilt, or detector. Cannot be read from dev. Dev-side checks worth doing: walk-forward stability of f01 IC within dev by 250-day block (scout says stable 0.049-0.068), and whether any rule that estimates feature signs from trailing data (allowed: positions() gets full history on held-out splits) would have adapted. A candidate that learns signs/weights from the trailing window, rather than fixing them from dev, is the natural test of "relation changed after day 1500".
- Do not spend selection looks diagnosing; ask the director whether a look on the plain f01 book (A.1 may already have one) exists.

## Round 1, stage r1e2 (exchange and build)

Read from the group: M000025 (A.1): plain f01 rank book on selection = coarse -0.8418, the incumbent's bucket, not beating it. So the BASE failed out of sample (dev 4.29, split-half inside dev had passed, M000023). My burst tilt on the same base was one bucket higher (0.0, E000038) but not +1 paired SE. Group B: no posts visible.

Reading: f01's dev relation is not there at dev strength on days 1505-1859. Fixed signs/weights from dev cannot be defended. Test: a rule that learns which single-feature rank books paid NET of their own turnover cost over a trailing window (past days only), and combines those.

Plan (fixed before any score; ~4 dev evals):
- X1 adaptive W=250: for each of 12 features, trailing series of (sign * gross return of its rank book - 10bp * its turnover); sign = sign of trailing gross mean; weight = max(0, t_net - 1). Book = sum of weight*sign*rankbook, gross 1. No feature passes -> keep yesterday's book. Min history 60 days.
- X2 same with W=120 (faster adaptation, noisier). Expect both well BELOW 4.29 on dev (price of not fixing f01); what matters is that it stays clearly above the incumbent's 0.27 and inside turnover 0.5.
- X3 best of X1/X2 on dev by design choice made now: W=250 unless W=120 is within 1 SE (then W=120, because selection is only 355 days after a change) + burst pseudo-book (f05 rank book on relative-detector burst days, flat otherwise) treated as a 13th book under the same rule.
- X4 red-team control for adaptivity (local, not a score): permute feature columns after day 750 (f01<->f07, f03<->f10) and check the rule re-finds the signal; and evaluator control: same rule fed labels lagged by one extra day should lose.
- Then at most two selection looks: X1-or-X2, and X3.
Would change my mind: adaptive rule on dev below ~1.5 or turnover > 0.45 -> dead end.

### r1e2 selection (two looks, both planned before any score; stage budget now 0)
- E000054 a_w250_burst: coarse 0.0, beats_incumbent_by_one_paired_se FALSE. reply said run_best_before = 0.8418 (another candidate in the run is one bucket higher).
- E000055 a_w250: coarse -0.8418 (incumbent bucket), FALSE.
- Pattern over the group 4 looks: without burst -0.84 (E000045 fixed f01, E000055 adaptive), with burst 0.0 (E000038, E000054). One bucket = about one SE of a 355-day Sharpe: not a measured effect.
- Posted this stage: M000040 (adaptive W250 dev), M000041 (adaptive+burst dev), M000042 (lag control uninformative), M000043 (swap simulation), plus the two selection messages n5/n6 (ids in bb).
- Conclusion: daily single-feature rank books chosen by dev or by trailing 250d net return do not carry to days 1505-1859. Nothing retuned.
- Next: find which candidate holds the +0.84 bucket (bb search --status verified, group B) and whether it differs by smoothing/turnover; on dev, test whether f01 net return decays late in dev at finer resolution (100-day blocks) and whether cost share (turnover 0.30 x 10bp = 3 bp/day vs gross 12) leaves the book fragile to a halving of IC; a stale-feature-row control for the adaptive rule is still not run.

## Round 2, stage r2e1 (blind draft): self-calibrating f05 burst tilt on a slow base

Plan (fixed before any evaluator score this round):
- Candidate family r2_*.py (generator gen_r2.py), no fit():
  base = rank book of SCORE (f03 = "R1", or z(f01)+z(f03) = "R2" as second reference), partial adjustment a=0.25, stateless replay K=49 (as groups/B/seat-1/pa_R1_a0p25.py).
  detector = today's cross-sectional std of f05 > 4 x median of the previous 250 days' spreads (min 20 past days) -- unchanged from round 1 (M000013).
  sign = sign of the mean gross return of the f05 rank book over all PAST flagged days (label known); no tilt until 10 past flagged days.
  burst day: w = normalise((1-k)*base_path + k*sign*rankbook(f05)); next day back on the base path (base path never sees the tilt).
  Grid fixed: k in {0.25, 0.5, 1.0}. Nothing else scanned.
- F1 (local fact): pure f05 rank book on burst days: bp/burst day, t, thirds, round-trip cost.
- X1: f03 base + 3 tilts on dev (4 evals). X2: R2 base + 3 tilts (4 evals). X3: lag-1 control for the declared k.
- Declared finalist BEFORE any score: k=0.5 on the f03 base (middle of grid), unless turnover in a third exceeds 0.45.
- Red team: (a) four 355-day windows (80/435/790/1145) paired gain +- SE and Sharpe added; (b) lag control; (c) simulation x3 from day 750 and bursts removed from day 750; (d) drop five best burst days.
- Would change my mind / dead end: tilt gain under 2 SE on either base, lag control keeps gain, false bursts after x3, or added Sharpe < 1.0 -> tilt alone cannot pass a gate (expected a priori: 1.5 bp/day gain is small against the 1.4 paired Sharpe needed).

### r2e1 outcomes before the selection look
- Evals: R1 base E000108 1.5891; k025 E000109 1.8579; k050 E000110 2.1374; k100 E000111 2.2051; R2 base E000112 4.9519; k025 E000114 5.2090; k050 E000116 5.4147; k100 E000117 5.3778; lag control E000118 1.2792. Details summary_r2.txt, sim_r2.txt, f1.txt.
- Posted M000107 (f05 burst fact), M000108 (R1 grid), M000109 (R2 grid), M000110 (lag control), M000111 (windows + drop5), M000112 (detector/sign simulation).
- Red team: (a) 4 of 4 windows above one SE at k=0.5 but Sharpe added 0.27-0.79, under 1.0: tilt alone cannot pass a gate; (b) lag loses t -4.12; (c) x3 and bursts-removed reduce correctly; extra: sign rule (all-history mean) never flips in 750 days after a sign flip; (d) 80 pct of gain remains.
- Selection look: r2_R1_k050.py (declared before any score), once. No change after it.

### r2e1 selection (one look, E000125)
- r2_R1_k050.py (cand e52cd0ec8099): coarse 1.6835, beats_incumbent_by_one_paired_se TRUE, health ok. run_best_before 0.8418. Posted as the selection result (see bb, after M000112). Second look NOT used (group rule: one per seat per round). Nothing retuned.
- Not isolated: share of the margin from the tilt vs the slow f03 base (base E000108 has no selection look). On dev the tilt adds 0.548 Sharpe, under 1.0 in every 355-day window.
- Weakness found: sign rule = mean over ALL past bursts; after a sign flip at day 750 it never turns within 750 days (sim_r2.txt). A bounded memory (e.g. last 20 bursts) would adapt but was not built or tested; do not tune it on selection.
- Next: (1) in the exchange stage, ask for / compare with a selection look on the untilted f03 a=0.25 base if another seat has one; (2) skeptic checks: future-perturbation invariance and cold-start = incremental for the module-state cache (cold call recomputes all history; not separately tested here beyond the replica matching the evaluator on dev); (3) gate needs about 1.4 paired Sharpe on a fresh slice: dev windows give candidate minus incumbent well above the tilt's share, driven by the slow base.

## Round 2, stage r2e2 (exchange and build)

Read from headers (no reading budget spent yet): M000099 (B): untilted f03 a=0.25 base, selection coarse 0.8418, beats TRUE. Mine (same base + burst tilt k=0.5, E000125) 1.6835. So the tilt twin is again exactly one bucket above its base: third pair (after f01 daily, adaptive W250). M000102 (A.1): EW-ridge h080 a=0.25 selection 0.8418, dev 4.6270.
Selection: group rule 3 = ONE look per seat this round; mine is spent (E000125). NO selection look this stage.

Plan (fixed before any score this stage):
- Y1 combine: A.1's ewr_h080 base (unchanged code) + my burst tilt k=0.5 (same detector/sign, declared size). Dev eval, paired vs E000106. Hypothesis: gain about +1.2 bp/day as on f03 and R2 bases. Would change my mind: gain under 2 SE.
- Y2 bounded sign memory: sign from the last 20 past bursts (one value, fixed now, not scanned) instead of all past bursts, f03 base k=0.5. Dev eval (expect identical or near to E000110) + sign-flip simulation from day 750 (must turn within about 20 bursts). Fixes the weakness found in r2e1.
- Y3 integrity (local, r2_R1_k050.py): future-perturbation invariance (book at day t unchanged when rows after t are altered) and cold call = incremental run.
- Y4 calibration of the one-bucket pattern: on dev, rolling 355-day windows, distribution of bucket(tilt) - bucket(base) from evaluator series E000110/E000108, and the same for the lag control E000118 (a tilt with no information).

### r2e2 outcomes (details summary_r3.txt, script summ_r3.py, messages msgs3/, generator mk_msgs_r3.py)
- Evals (dev only): E000126 r3_ewr_base (copy of A.1 ewr_h080, cached from E000106) 4.6270; E000127 r3_ewr_k050 5.0359, turnover 0.2300; E000128 r3_R1_k050_m20 2.1374 (series identical to E000110).
- Y1: tilt on EW-ridge base +1.041 bp/day (t 5.03), thirds 0.459/1.463/1.200, Sharpe added 0.409; windows 0.174/0.594/0.403/0.556 (4 of 4 above one SE); drop-5 t 4.51. Posted M000121.
- Y2: 20-burst sign memory: identical on dev; after simulated sign flip at 750 turns at day 1015 (12 bursts, 265 days) where all-history never turns. Posted M000122. Still too slow for a 355-day slice.
- Y3: cold call = incremental (40 days, diff 0.0) and later-data invariance (diff 0.0) for r2_R1_k050, m20, ewr_k050. Posted M000123.
- Y4: rolling 355-day windows: tilt vs base one bucket up in 0.696 (f03) / 0.500 (R2) / 0.575 (EW-ridge) of windows, never down; lag control never up (88 down, 126 same). Selection pair M000099 (base 0.8418) vs M000113 (tilt 1.6835) = one bucket. Posted M000124.
- Selection looks this stage: 0 (group rule: one per seat per round, spent in r2e1 on E000125).
- Reading budget used: 2 of 12 (M000099, M000102).
- State: r2_R1_k050.py stays the seat's finalist (E000125). r3_ewr_k050.py is the strongest dev candidate with no dev-fitted relation (5.0359) but has no selection look; its base alone got 0.8418 with beats FALSE (M000102).
- Next: (1) if a look is granted next round, pre-declare r3_ewr_k050.py OR the m20 variant of the finalist, not both; (2) the tilt is worth 0.41-0.55 Sharpe on dev, so a gate pass needs the base to carry about 0.9 or more over the incumbent on a fresh slice: that is the trade-rate effect (M000099), not this seat's component; (3) a faster sign rule (e.g. stop tilting after 3 consecutive losing bursts) is untested.
