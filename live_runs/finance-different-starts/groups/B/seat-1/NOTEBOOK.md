# NOTEBOOK - seat B.1 (group B, the long shot without f01)

Seat directory: groups/B/seat-1 (this file lives there). All paths below are relative to the run directory.

## Round 1, stage r1e1 (blind draft) - entry opened

### Orientation (what I read)
- roles/CONSTITUTION.md, TOOLS.md, explorer.md (binding).
- groups/B/charter-r1.md (my steps: "Seat B.1: how big to be").
- context/PROBLEM.md, context/CANDIDATE.md.
- M000010 (conjecture, p 0.15) through `bb read` (1 of 12 reads used).
- Scout artifacts: F5 (f05 burst days), F4 (feature/label relation), F3 (persistence).
- groups/_roles/synthesist/scratch/x18_paired2.py + .out.txt (construction of the arms; NOT evidence; its forecast has f01).

### Task in one line
First test of M000010 on an f01-free forecast:
  F[t] (bp) = 5.1 * EMA_hl2(demeaned f03) + (burst day ? 4.9 * demeaned f05 : 0)
  Arm A: w = F / sum|F| every day (gross 1 daily).
  Arm B: w = F / K, K = trailing mean of sum|F| over PAST ORDINARY days / 0.7; burst days left to the evaluator's cap.
KILL RULE (the conjecture's own): dead if B's dev net Sharpe is not >= 1% above A's, or B's active_fraction < 0.9.

### Constraints I must keep
- No f01 in any form; no signal built from past returns. One f01 control evaluation at most (not planned).
- Scores only from SW eval. Private replica numbers are thinking aids, never posted as scores.
- Blind stage: no reading of other exploring seats' round-1 messages.
- Hard limits: turnover <= 0.5, active_fraction >= 0.8.
- About 4 dev experiments; at most one finalist to selection (charter ground rule 7: one look).
- Pass --round 1 --seat B.1 on every eval (prefix already carries --stage r1e1; do not add another).

### Plan (written before any evaluation)
E1. Arm A (gross 1 daily) on dev.                      } paired first test of M000010
E2. Arm B (fixed scale, ordinary gross 0.7) on dev.    } prediction written BEFORE either runs (see below)
E3/E4 (only if B survives the kill rule): ordinary gross 0.6 and 0.9 (lowest and highest first), is the optimum interior?
Red team: (a) size vs prediction, (b) paired gain by third (sharpe_diff_test on the daily series), (c) optional accounting check (arm A at constant gross 0.7).
Then one finalist to selection: B if it survived kill rule + red team, A otherwise.

What would change my mind:
- B < A*1.01 on dev net Sharpe or active_fraction < 0.9 -> dead_end, close, no rescue with more parameters.
- Gain several times the prediction, or rising monotonically as ordinary gross shrinks below what the formula asks -> artefact ("winning by holding less of a weak carrier"), not evidence for m/(v+m^2).
- Gain carried by one third -> not a result.

### PREDICTION, written BEFORE the first evaluation (no SW eval has been run by this seat yet)

Source of the inputs: (1) scout numbers by hand, (2) a PRIVATE replica of arm A ONLY
(scratch/emulate.py on cands/armA_norm; output out/prediction_before_eval.txt, written by
scratch/predict.py). Arm B has NOT been simulated anywhere at this point. Replica figures are not
evaluator scores.

(1) By hand from the scout's numbers (bp per day, per unit of gross):
  - ordinary day: gross return = IC 0.0243 (EMA hl 2 of f03, M000004) x label xs sd 186 x 1.2533 = 5.7;
    cost = turnover 0.19 (M000003) x 10 = 1.9; the day after a burst pays about 14 to leave the burst book
    -> m_o about 3.0 to 3.7; v_o = (186 x sqrt(pi/2/40))^2 = 36.9^2 = 1360.
  - burst day: gross = 4.907 x 9.895 x 1.2533 = 60.9 (M000005); entry cost sqrt(2) x 10 = 14.1 -> m_b about 47;
    v_b about 38^2 = 1450 (plus the spread of the day's mean).
  - m/(v+m^2): ordinary about 0.0022-0.0027, burst about 0.0128 -> burst/ordinary gross about 4.8 to 5.9;
    two-state gain of ordinary gross 0.7 over 1.0: about +13%.

(2) From the private replica of arm A (out/prediction_before_eval.txt), per unit of gross, net of costs:
  - m_ordinary = +3.586 bp, v_ordinary = 1333.7 bp^2 (1416 days; 80 of them are the day after a burst, mean -9.0 bp)
  - m_burst    = +46.450 bp, v_burst = 1235.6 bp^2 (84 days)
  - m/(v+m^2): ordinary 0.002663, burst 0.013689
  - RATIO the formula asks for, burst-day gross / ordinary-day gross = 5.14
    -> with burst days at the cap, ordinary gross g* = 0.195 (far BELOW 0.5, the level active_fraction counts)
  - PREDICTED RELATIVE GAIN OF ARM B (ordinary gross 0.7) OVER ARM A: +11.7% of dev net Sharpe
    (two-state formula: arm A's ordinary days scaled by 0.7, its burst days kept at 1).
    Same formula at other ordinary grosses: 0.9: +3.4%, 0.8: +7.2%, 0.6: +16.7%, 0.5: +22.4%, 0.195: +36.3%, 0.1: +33.1%.
    By third at 0.7: +14.9%, +7.6%, +15.0%.
  - Left out of the two-state formula: (i) sizing by dispersion inside ordinary days (cv of sum|F| = 0.1125,
    worth at most about +1.3% of the ordinary-day gross mean, i.e. a few tenths of a percent of Sharpe);
    (ii) trips in/out of burst books are sub-additive (about sqrt(1+g^2) per leg): at g = 0.7 the entry saving
    (about 1.8 bp on 84 days) and the exit shortfall against the formula (about 2.2 bp on 80 days) nearly cancel.
  - active_fraction of the fixed-K book (burst at cap): 0.7 -> 0.997; 0.65 -> 0.978; 0.6 -> 0.921; 0.55 -> 0.808; 0.5 -> 0.531.

WHAT I COMMIT TO (the numbers the test is compared with):
  P1. First test: B(0.7) beats A by +11.7% of dev net Sharpe (I will call the size "as predicted" inside +9% to +14.5%);
      B's active_fraction about 0.997, turnover lower than A's. The conjecture's kill rule is therefore expected to PASS.
  P2. Follow-up: NO interior maximum in 0.6..0.9. Sharpe rises monotonically as ordinary gross falls
      (0.9 < 0.8 < 0.7 < 0.6); the formula's own optimum is 0.195, outside what active_fraction allows, so the
      best ALLOWED book sits at the lowest ordinary gross the limit permits (fixed K: about 0.55-0.6).
      This is the OPPOSITE of the conjecture's prediction (b) (interior, 0.65-0.85), and it follows from the
      same formula because this carrier is weak: s^2 = m^2/v is 0.0096 on ordinary days against 1.75 on burst days.
  P3. Consequence for the red team, stated in advance: on THIS forecast the formula's gain IS "hold less of a weak
      carrier". Sign cannot separate the conjecture from the artefact; only size (P1) and the place where the gain
      stops rising (formula: Sharpe should FALL again below ordinary gross about 0.2) can.
  Falsifiers: gain at 0.7 below +6% or above +25%; a non-monotone pattern over 0.6..0.9; a gain carried by one third.

### FIRST TEST - OUTCOME (evaluator, dev split)
- E000010 arm A (gross 1 daily): net Sharpe 2.5164 (se 0.406), gross 3.7905, turnover 0.3175, gross_exposure 1.0,
  active_fraction 1.0; thirds 2.196 / 3.385 / 1.955. Posted as M000020.
- E000011 arm B (fixed K, ordinary gross 0.7): net Sharpe 2.7401 (se 0.398), gross 4.0101, turnover 0.2473,
  gross_exposure 0.7203, active_fraction 0.998; thirds 2.530 / 3.597 / 2.084. Posted as M000021.
- Gain B over A: +8.9% (predicted +11.7%; 0.76 of the prediction; just UNDER my committed band of +9%..+14.5%).
  By third: +15.2%, +6.3%, +6.6% (predicted +14.9%, +7.6%, +15.0%): the shortfall is all in the last third.
- KILL RULE: PASSED (needs >= +1% and active_fraction >= 0.9; got +8.9% and 0.998).
- Paired sharpe_diff_test (out/sdt_E000011_vs_E000010.txt): delta +0.2238, se 0.0502, z 4.45;
  thirds +0.334 (z 3.30), +0.213 (z 2.57), +0.129 (z 1.36). Positive in all three thirds.
- The private replica reproduces the evaluator's daily net series of both arms to 5e-18
  (scratch/check_replica.py). The evaluator's Sharpe uses the sample sd (ddof = 1).

### What the private replica says about WHY the gain is below the formula (NOT scores; out/replica_scan1.txt, replica_scan2.txt)
- "twostate" control (ordinary days renormalised to a CONSTANT 0.7, burst days at 1; no K, no forecast-proportional
  gross): replica gain +10.4% over A, i.e. MORE than arm B's +8.9%. So in the replica all of B's gain is the smaller
  ordinary book; the fixed K itself is about -1.5 points (thirds: +1.9, -0.2, -7.0 points against twostate).
- Trip costs explain why twostate (+10.4%) is under the two-state formula (+11.7%): leaving a burst book costs
  about 10*sqrt(1+g^2) bp whatever the ordinary gross, the formula scales it with g.
- Scan over ordinary gross (fixed K): gain rises from +2.4% (0.9) through +13.0% (0.6) to a maximum near 0.30 (+22.5%),
  then FALLS (0.2: +21.0%, 0.1: +13.4%). Formula's optimum was 0.195 with +36%. Shape as predicted (P2), size at the
  low end much smaller than the formula (fixed trip costs).
- active_fraction of the fixed-K book: 0.7 -> 0.998, 0.65 -> 0.983, 0.6 -> 0.922, 0.55 -> 0.815, 0.5 -> 0.549.

### Evaluations planned next (each backs one posted claim)
- armB_fixed_g060, armB_fixed_g090: the brief's follow-up (is the optimum interior?).
- ctl_twostate_g070: decomposition (is the gain the smaller ordinary book or the fixed K?) -> paired test against E000011.
- ctl_const_g070: red-team (c), accounting.
- armB_fixed_g030, g020, g010: red-team (a), does the gain keep rising below what the formula asks for (0.195)?
  These three break active_fraction by design (about 0.056): diagnostics only, never finalists.

### FOLLOW-UP AND RED TEAM - OUTCOME (evaluator, dev split; summary in out/evaluator_replies_summary.txt)
| eval | arm | net Sharpe | vs A | turnover | gross_exposure | active_fraction | thirds |
|---|---|---|---|---|---|---|---|
| E000010 | A: F/sum|F|, gross 1 daily | 2.5164 | - | 0.3175 | 1.000 | 1.000 | 2.196/3.385/1.955 |
| E000024 | B fixed K, ordinary gross 0.9 | 2.5763 | +2.38% | 0.2920 | 0.902 | 1.000 | 2.342/3.459/1.913 |
| E000011 | B fixed K, 0.7 (the pre-registered leap arm) | 2.7401 | +8.89% | 0.2473 | 0.720 | 0.998 | 2.530/3.597/2.084 |
| E000023 | B fixed K, 0.6 | 2.8425 | +12.96% | 0.2249 | 0.625 | 0.922 | 2.643/3.669/2.201 |
| E000028 | B fixed K, 0.3 (DIAGNOSTIC, breaks active_fraction) | 3.0837 | +22.54% | 0.1629 | 0.341 | 0.056 | 2.945/3.694/2.582 |
| E000030 | B fixed K, 0.2 (DIAGNOSTIC) | 3.0440 | +20.97% | 0.1442 | 0.246 | 0.056 | 2.949/3.511/2.641 |
| E000031 | B fixed K, 0.1 (DIAGNOSTIC) | 2.8533 | +13.39% | 0.1252 | 0.150 | 0.056 | 2.822/3.133/2.581 |
| E000025 | two-level control: ordinary 0.7 constant, burst 1 | 2.7771 | +10.36% | 0.2470 | 0.717 | 1.000 | 2.488/3.604/2.222 |
| E000026 | accounting: A x 0.7 every day | 2.5164 | +0.00% | 0.2223 | 0.700 | 1.000 | 2.196/3.385/1.955 |

Paired sharpe_diff_test (out/sdt_*.txt), delta / se / z, then z by third:
- B(0.7) vs A: +0.224 / 0.050 / 4.45; thirds 3.30, 2.57, 1.36.
- two-level(0.7) vs A: +0.261 / 0.038 / 6.87; thirds 4.69, 4.26, 3.33.
- B(0.7) vs two-level(0.7): -0.037 / 0.040 / -0.93; thirds +0.59, -0.11, -1.89.  <- the fixed K adds nothing detectable
- B(0.6) vs B(0.7): +0.102 / 0.018 / 5.74. B(0.7) vs B(0.9): +0.164 / 0.028 / 5.82.
- B(0.3) vs B(0.6): +0.241 / 0.093 / 2.59. B(0.3) vs B(0.2): +0.040 / 0.059 / 0.68. B(0.2) vs B(0.1): +0.191 / 0.080 / 2.37.

Reading (what the evidence supports, and what it does not):
1. KILL RULE passed. Size 0.76 of the prediction (just under my committed band).
2. P2 held: no interior optimum in 0.6..0.9 (the conjecture's prediction (b) fails on THIS forecast, as the formula itself
   says for a weak carrier). Measured maximum at ordinary gross 0.2-0.3 (formula 0.195), falls at 0.1: not an unbounded
   "less trading is better" artefact. But the optimum sits where active_fraction is 0.056: the hard limit decides.
3. All of B's gain is the smaller ordinary book: the two-level control (no K) gets +10.4%. The fixed K (gross
   proportional to the day's forecast) contributes -0.037 +/- 0.040: nothing detectable. Posted as dead end M000026.
   Data: carrier dispersion cv 0.1125; slope of unit-gross return on dispersion -4.7 +/- 8.6 bp (needs +6.2). Low power.
4. Formula over-predicts size (0.76 at 0.7, 0.58 at its optimum): trip cost out of a burst book is about 10 bp per leg
   regardless of the ordinary gross; the two-state formula scales it away.
5. Accounting: constant 0.7 reproduces A to 17 digits (E000026). Replica reproduces evaluator series to 5e-18.
6. NOT a statement about a forecast with f01 (strong carrier). There the formula would ask for a much higher ordinary
   gross and prediction (b) could hold; untested here.

Messages posted so far: M000020 (control A), M000021 (first test, kill rule), M000025 (two-level control),
M000026 (dead end: fixed K), M000030 (scan 0.6-0.9), M000033 (below the optimum), M000034 (accounting).

### FINALIST DECISION (before the selection look)
- Brief: "arm B if it survived the kill rule and the red-team test, arm A otherwise."
- Kill rule: passed. Red team as written: (a) size 0.76x, optimum near predicted, falls below it -> pass;
  (b) thirds all positive (z 3.30, 2.57, 1.36) -> pass; (c) accounting -> pass.
- So the finalist is the PRE-REGISTERED arm B: cands/armB_fixed_g070 (fixed K, 0.7), cand_id 923eb638f682.
- I do NOT switch to the two-level control (higher on dev by 0.037, z 0.93, simpler, no exposure to f03's scale) and do
  NOT move to 0.6 (higher on dev, closer to the limit): both would be post-hoc choices on dev. The two-level control
  is on the board (M000025) for the exchange stage; a question to the director is posted about which form to carry.
- One selection look only (charter ground rule 7).

### SELECTION LOOK (one, the only one this stage)
- E000045: cands/armB_fixed_g070 on the selection split: coarse score 1.6835465002 (step 0.8418; incumbent -0.8418),
  beats_incumbent_by_one_paired_se = true, health ok. Posted as M000043. Selection budget: 1 of 2 per stage used;
  I do not use the second (charter ground rule 7).
- The look says nothing about sizing: arm A and the two-level control were NOT taken to selection.

### The two legs on dev (out/legs_by_third.txt, from the evaluator's series; posted as M000042)
- Arm A, bp per day net: carrier days +4.34 (t 4.36; thirds +3.72/+6.17/+3.12), burst days +46.45 (t 12.0),
  day after a burst -9.03, burst event (2 days) +19.39 (t 5.46; thirds +16.2/+25.4/+17.0).
- Both legs positive after costs in every third: the charter's stop rule is NOT met.
- Burst events earn 35% of arm A's net return on 11% of the days (45% in arm B). So the carrier still earns most of the
  dev return: "weak" means weak per unit of variance per day, not worthless. If f03 fades on held-out data (the scout saw
  it weaken in days 1250-1499; the raw-f03 incumbent's coarse selection score is negative) the ordinary book becomes a drag
  and every reduction of it helps: that would be a reason about f03, not about the formula.

### CLOSING ENTRY, stage r1e1
What I tried: the first test of M000010 on the f01-free forecast (A vs B), the follow-up scan (0.9, 0.6), three
red-team tests (size incl. three diagnostic arms below the limit, thirds, accounting), a decomposition control
(two-level), one selection look. 9 dev evaluations, 1 selection look. No f01 anywhere, no control run of f01, no
signal from past returns, no fit().

What I learned:
1. M000010 passes its own kill rule here: B(0.7) +8.9% over A (z 4.45), active_fraction 0.998. Predicted +11.7%.
2. The gain is the smaller ordinary book next to a full burst book (two-level control +10.4%, z 6.87, uniform over
   thirds). The fixed K, the conjecture's distinctive construction, adds nothing detectable (-0.037 +/- 0.040).
3. The formula m/(v+m^2) gets the sign, the place of the optimum (0.2-0.3 measured, 0.195 predicted) and about three
   quarters of the size in the allowed range; it over-predicts more as the book shrinks because the trip out of a burst
   book costs about 10 bp per leg regardless of the ordinary gross.
4. Prediction (b) of the conjecture (interior optimum 0.65-0.85) fails on this forecast; my own prediction P2 (boundary)
   held. Inside the hard limits the dev-best book is the one nearest the active-fraction limit: the limit, not the
   formula, sets the size. Whether that counts as "winning by trading less" is a judgment for the director (M000044).
5. Nothing here speaks to a forecast with f01.

Messages posted this stage: M000020, M000021, M000025, M000026, M000030, M000033, M000034, M000042, M000043,
M000044 (question), M000045 (method).

What I could not check:
- The sizing gain on held-out data: only arm B went to selection, and one coarse look cannot separate B from A.
- A strong-carrier forecast (f01), where the interior optimum and the fixed K could show: excluded by the charter.
- Whether expected return scales with the day's forecast dispersion: cv 0.11 gives the test almost no power.
- Whether the f03 carrier still pays on held-out data.
- The relative burst rule (3 x trailing median): it never differed from the absolute rule on dev.
- f03's scale on held-out data, on which the fixed K's gross and active_fraction depend (health ok on selection, no
  metric values are returned there).
- A trip-cost-aware version of the formula as a PRE-registered prediction (I only explained the shortfall afterwards).

The assumption the conclusion leans on most: that the two kinds of day keep their dev profile out of sample (burst
days with m^2/v far above ordinary days), i.e. f05's burst relation persists and stays one-day.

What I would do next (exchange stage, step 4 of the brief):
a. Repeat A / fixed-K B / two-level on the merged carrier (f03 + B.2's f07*f10), prediction first, this time with the
   trip cost in the formula (entry and exit about 10*sqrt(1+g^2) bp per leg) so that size is predicted, not explained.
b. Carry the construction the director picks (M000044); my evidence favours the two-level book (no K).
c. If B.2's band survived: the band changes the cost of the trip in and out of burst books, which is exactly what caps
   the sizing gain, so size the banded book and re-measure.
d. Do not lower the ordinary gross below 0.7 without a decision: the scan is monotone to the limit.

Where things are (all under groups/B/seat-1):
- cands/<arm>/strategy.py: every arm; written by scratch/make_cands.py from ONE template (MODE, G_ORD differ).
  Evaluated: armA_norm (E000010), armB_fixed_g070 (E000011 dev, E000045 selection), g060 (E000023), g090 (E000024),
  g030 (E000028), g020 (E000030), g010 (E000031), ctl_twostate_g070 (E000025), ctl_const_g070 (E000026).
  Generated but never evaluated (replica only): armB_fixed_g050, g080, g100, ctl_twostate_g060.
- scratch/emulate.py: private replica (matches the evaluator's daily series to 5e-18); scan.py, scan2.py: replica scans;
  predict.py: the prediction; mkpairs.py: argument files for sharpe_diff_test; dispersion.py, legs_by_third.py: data facts;
  check_replica.py; summ.py.
- out/: prediction_before_eval.txt (written 09:58:36 local, before E000010 at 09:59:30), eval_*.json (evaluator replies),
  evaluator_replies_summary.txt, sdt_*.txt (paired tests), carrier_dispersion.txt, legs_by_third.txt,
  replica_scan1.txt / replica_scan2.txt (PRIVATE, not scores).
  Do NOT regenerate carrier_dispersion.txt, legs_by_third.txt or scratch/emulate.py: posted messages carry their sha256.
- msgs/: the JSON of every posted message.

### Status log
- [checkpoint 1] orientation done, notebook created.
- [checkpoint 2] prediction written (before any evaluation).
- [checkpoint 3] first test evaluated and posted (M000020, M000021).
- [checkpoint 4] follow-up, red team and decomposition evaluated and posted (M000025, M000026, M000030, M000033, M000034).
- [checkpoint 5] selection look done (E000045, M000043); M000042 (fact), M000044 (question), M000045 (method) posted.
- [closed] stage r1e1 complete for this seat.

---

## Round 1, stage r1e2 (exchange and build) - entry opened

### Orientation
- Re-read CONSTITUTION.md, TOOLS.md, explorer.md, the charter, PROBLEM.md, CANDIDATE.md and this notebook.
- Brief for this stage: step 4 of my charter: repeat the A/B (sizing) on the group's FULL carrier (B.2 holds the
  f07*f10 leg) and, if B.2's band survived, on the banded book. About 4 dev experiments. At most two finalists.
- Group headers seen (bb search --channel B --round 1 --not-mine): M000023, M000024, M000046, M000047, M000051,
  M000052, M000053, M000054, M000059, M000060, M000062, M000064 (all B.2). Reading budget: 12 full reads.
- Same constraints as stage 1: no f01 in any form, no signal from past returns, scores only from SW eval,
  prediction written BEFORE the evaluations, paired comparisons, hard limits turnover <= 0.5 / active_fraction >= 0.8.

### Status log (r1e2)
- [checkpoint r1e2-1] orientation done, group headers listed; next: read B.2's key messages, then plan + prediction.

### What the group produced in stage r1e1 (read in full: M000024, M000047, M000053, M000059, M000046, M000054, M000064, M000065; 8 of 12 reads)
- B.2's carrier: 5.8 x demeaned f07*f10, EMA half-life 2.75 (dev scan), plus the f05 burst leg, gross 1: E000027, 2.9846.
  One band 0.50 around the whole target: 3.0307 (E000029; +1.54%, paired z 0.37: kill rule passed by 0.04 points).
  Band on the slow book + separate one-day burst leg (arm C): 3.0662 (E000039). Dollar-neutral band (common shift): 3.0793
  (E000044; +1.60% over the plain band, z 1.95). None of the band variants is 1 se from the best EMA.
- B.2's control E000038 (arm A scaled each day to the one-band book's gross: 0.754 on burst days, 0.956 on other days):
  2.8354, 5.0% BELOW arm A (z -5.2). That is M000010 run backwards: taking gross OFF burst days costs Sharpe.
- B.2's day-type split (M000059) of the f07*f10 book: +46.6 bp on burst days, -10.3 the day after, +7.31 on other days.
- B.2's open conjecture M000065 (p 0.55): neutral band around a slow target pre-smoothed with half-life 1, burst leg
  separate; proposed for this stage on the full carrier. Scratch file groups/B/seat-2/scratch/armD_band_on_ema.py.
- Nobody has scored the MERGED carrier (f03 with f07*f10) yet (bb search, 10:37).

### Plan for stage r1e2 (written before any evaluation of this stage)
Forecast M (bp), no f01, nothing from past returns, each leg exactly as the seat that held it evaluated it:
  slow[t] = 5.1 x EMA_hl2(demeaned f03) + 5.8 x EMA_hl2.75(demeaned f07*f10);  F[t] = slow[t] + (burst day ? 4.9 x demeaned f05 : 0)
  (cross-sectional correlation of f03 with the product +0.02, joint slopes 5.05 / 5.70: scout F6, so the legs simply add.)
X1. The A/B of M000010 on M: arm A (F/sum|F|), arm B_K (fixed K, mean ordinary gross 0.7: the conjecture's literal arm),
    arm B_2 (two-level: ordinary days at a constant 0.7, burst days at 1). 3 evaluations.
X2. Where is the optimum on M? Two-level at the formula's predicted optimum and below it (diagnostic arms, they break
    active_fraction by design) and at one level inside the limit. 2-3 evaluations.
X3. Sizing on a banded book (B.2's band, M000054 code): banded control and banded two-level 0.7. 2 evaluations.
    Prediction for X3 is written separately before those two runs.
X4. Red team: size against the prediction, paired gain by third, and the question the brief asks ("is it only holding less
    of a carrier that earns little?") answered by the comparison of the two carriers: the formula says the gain must
    SHRINK when the carrier gets stronger.
Then one selection look (charter ground rule 7: one per seat per stage).

### PREDICTION for X1/X2, written BEFORE any evaluation of this stage (out/prediction2_before_eval.txt, 10:37 local)
Inputs: a PRIVATE replica of arm A of forecast M ONLY (scratch/replica_m_armA_norm.npz). No sized arm of M has been
simulated or evaluated at this point. Replica figures are not evaluator scores.

Formula F1 = the conjecture's two-state formula with the trip cost put in (scratch/predict2.py): plain ordinary days
scale with g exactly; a burst day pays c x T x phi(g) to enter and the day after pays c x T x phi(g) to leave, with
phi(g, rho) = sqrt(1 + g^2 - 2 g rho) / sqrt(2 - 2 rho) and rho pinned by arm A's own turnover on those days (nothing
fitted to a sized arm). CHECK of F1 on the stage-1 forecast (f03 carrier), where the evaluator's answers already exist
(out/prediction2_calibration_f03.txt): F1 gives +10.35% at 0.7 (evaluator, E000025 against E000010: +10.36%) and an
optimum at 0.29 (evaluator scan of the fixed-K book: maximum between 0.2 and 0.3, M000033). That check is a
retro-diction; what follows is the prediction on a forecast F1 has not seen.

Arm A of M in the replica, per unit of gross, net of costs (bp):
  plain ordinary days (1336): +8.12, sd 40.2 | day after a burst (80): -7.65 | burst days (84): +47.19, sd 35.8
  m_ordinary = +7.23, v_ordinary = 1600; m_burst = +47.19, v_burst = 1283; m^2/v = 0.0327 against 1.736.
  m/(v+m^2): 0.004377 against 0.013447 -> the plain formula F0 asks for burst/ordinary gross 3.07, i.e. ordinary 0.33.
  (stage-1 f03 carrier for comparison: m_ordinary +3.59, m^2/v 0.0096, ratio 5.14, ordinary 0.195.)

WHAT I COMMIT TO:
  Q1. Two-level 0.7 over arm A on M: +5.3% of dev net Sharpe (F1; F0 says +6.3%). "As predicted" = inside +4.8%..+5.8%.
      That is HALF of the +10.4% measured on the f03 carrier: the gain must shrink because the carrier is stronger.
      By third: +6.1%, +3.4%, +6.9%. Falsifier: a gain of 8% or more (the artefact reading: "any cut helps as much"), or below 3%.
  Q2. Fixed K 0.7 (the conjecture's arm) over arm A: between +3% and +6.5%; active_fraction about 0.986; kill rule
      (>= +1%, active_fraction >= 0.9) expected to PASS. Fixed K minus two-level: inside +/- 2 paired se of zero
      (point guess -0.03 Sharpe points, as on f03: dispersion cv is 0.146 here, 0.1125 there; sizing by dispersion can
      add at most a factor sqrt(1+cv^2) = 1.011 to the ordinary-day Sharpe, less than one se).
  Q3. Location: NO interior optimum inside the allowed range of the two-level book (0.5..1). F1: +1.7%, +3.5%, +5.3%,
      +7.0%, +8.3% at 0.9, 0.8, 0.7, 0.6, 0.5; maximum +8.65% at 0.43; then it FALLS: +6.5% at 0.3, +0.3% at 0.2,
      -12.5% at 0.1. The top is flat (0.40 to 0.50 within 0.3 points), so on M the active-fraction limit costs almost
      nothing, where on f03 it cost half the available gain. Distinctive number to test: at ordinary gross 0.2 the gain
      is GONE on M (+0.3%); on the f03 carrier the same level still gave +21% (E000030).
  Q4. Merged arm A itself: about 3.68 on dev (replica), against 2.516 (f03 + burst, E000010) and 2.985 (f07*f10 + burst, E000027).
FINALIST RULE, fixed now: the leap finalist is the two-level book at 0.7 on M (EMA version, a pure function of the
  history) if it passes the kill rule, lands inside the Q1 band and has a positive paired gain in every third; arm A of M
  otherwise. The fixed-K book replaces it only if it beats the two-level book by more than 2 paired se. 0.7 is the
  conjecture's level and is not moved (M000044 is unanswered). No banded book goes to selection from this seat.

### Status log (r1e2, continued)
- [checkpoint r1e2-2] group messages read, plan + prediction written (no evaluation run yet this stage).

### X1 - OUTCOME (evaluator, dev split; replies in out/eval_m_*.json, paired tests in out/sdt_E00006*_vs_*.txt)
| eval | arm (merged forecast M) | net Sharpe | vs A | turnover | gross_exposure | active_fraction | thirds |
|---|---|---|---|---|---|---|---|
| E000063 | A: F/sum|F|, gross 1 daily (cands/m_armA_norm) | 3.6810 (se 0.414) | - | 0.2891 | 1.000 | 1.000 | 3.462/4.609/3.010 |
| E000065 | two-level: ordinary 0.7, burst 1 (cands/m_twostate_g070) | 3.8772 | +5.33% | 0.2268 | 0.717 | 1.000 | 3.675/4.765/3.217 |
| E000067 | fixed K, mean ordinary gross 0.7 (cands/m_fixed_g070) | 3.9026 | +6.02% | 0.2290 | 0.727 | 0.986 | 3.740/4.901/3.099 |
Paired sharpe_diff_test, delta / se / z, then z by third:
- two-level vs A: +0.196 / 0.034 / 5.71; thirds 3.69, 3.05, 3.20.
- fixed K vs A:   +0.222 / 0.055 / 4.00; thirds 3.20, 3.97, 0.85.
- fixed K vs two-level: +0.025 / 0.056 / 0.45; thirds +1.16, +2.15, -1.15.
Against the prediction:
- Q1 HELD: +5.33% measured, +5.3% predicted (band 4.8..5.8); thirds +6.2/+3.4/+6.9 measured, +6.1/+3.4/+6.9 predicted.
  The gain is half of the f03 carrier's +10.4%, as the formula says for a carrier with m^2/v 0.0327 instead of 0.0096.
- Q2 HELD: fixed K +6.02% (band +3..+6.5), active_fraction 0.986 as predicted, kill rule PASSED; fixed K minus two-level
  +0.025 +/- 0.056 (inside 2 se; my point guess of -0.03 had the wrong sign, both are noise).
- Q4 HELD: arm A of M 3.681 (replica 3.681).
- Finalist rule so far: two-level 0.7 passes the kill rule, is inside the Q1 band, positive in every third (z 3.69, 3.05,
  3.20). Fixed K does not beat it by 2 se. -> the finalist is cands/m_twostate_g070 unless X2/X4 turn something up.
Data facts (out/merged_daytype_dispersion.txt, from the evaluator's series): merged arm A by kind of day: burst +47.19,
day after -7.65, other +8.12 bp (f03 book: +46.45, -9.03, +4.34). Dispersion of the merged carrier: cv 0.146; slope of
the unit-gross carrier return on relative dispersion +12.3 bp (se 7.2, t 1.70; proportionality needs +9.5): the
mechanism behind the fixed K is not contradicted here (on f03 the slope was -4.7 +/- 8.6), but its ceiling is
sqrt(1+cv^2) = 1.011 on the ordinary-day Sharpe, about 0.02 Sharpe points, under half a paired se: not detectable on dev.

### Status log (r1e2, continued)
- [checkpoint r1e2-3] X1 evaluated (E000063, E000065, E000067), paired tests run; posting next.

### X2 - OUTCOME (evaluator, dev split): where is the optimum on M? (two-level book, ordinary gross g)
| eval | g | net Sharpe | vs A (E000063) | predicted (F1) | turnover | gross_exposure | active_fraction |
|---|---|---|---|---|---|---|---|
| E000065 | 0.7 | 3.8772 | +5.33% | +5.32% | 0.2268 | 0.717 | 1.000 |
| E000079 | 0.6 | 3.9407 | +7.05% | +7.03% | 0.2073 | 0.622 | 1.000 |
| E000080 | 0.4 (DIAGNOSTIC, breaks active_fraction) | 3.9987 | +8.63% | +8.55% | 0.1705 | 0.434 | 0.056 |
| E000081 | 0.2 (DIAGNOSTIC) | 3.6949 | +0.38% | +0.29% | 0.1377 | 0.245 | 0.056 |
Paired: 0.6 vs 0.7 +0.063 / 0.017 / z 3.72 (thirds z 2.32, 1.26, 2.61); 0.4 vs 0.6 +0.058 / 0.055 / z 1.06;
0.4 vs 0.2 +0.304 / 0.112 / z 2.72; 0.2 vs A +0.014 / 0.211 / z 0.07.
Q3 HELD: no interior optimum above 0.5; best measured level 0.4 (formula 0.43; f03 carrier: 0.3 measured, 0.29 formula);
flat top (0.4 not distinguishable from 0.6); at 0.2 the gain is GONE (f03 carrier: still +21% at 0.2).
Posted: M000073 (merged control), M000074 (two-level 0.7, prediction vs outcome), M000075 (fixed K, kill rule), and the
scan (id in the status log below).
- [checkpoint r1e2-4] X2 evaluated (E000079, E000080, E000081) and posted as M000077.

### X3 - sizing on a BANDED book: design and PREDICTION, written before either banded evaluation (10:46 local)
Did B.2's band survive? By its own kill rule yes, by 0.04 points (M000024; paired z 0.37; B.2's question M000063 says the
margin is below the paired se). The brief's condition ("if B.2's band survived") is met on paper, so the test is run.
Banded book = B.2's layout for the full carrier (conjecture M000065, code M000054), applied to the merged slow forecast:
dollar-neutral band, half-width 0.50 x mean cross-sectional sd of the gross-1 slow target, around the slow target
5.1 x dm f03 + 5.8 x dm f07*f10 pre-smoothed with half-life 1, burst leg separate for one day. Nothing scanned by me:
0.50 is B.2's solver value for ITS carrier (not re-solved for the merged one), half-life 1 is M000065's fixed value.
Arms: cands/b_band_g100 (the banded book as it is) and cands/b_band_g070 (ordinary days: 0.7 x the banded slow book;
burst days unchanged). One template, G_ORD differs (scratch/make_cands3.py).
Prediction from a PRIVATE replica of the banded CONTROL only (out/prediction3_banded_before_eval.txt):
  R1. Banded control about 3.76 on dev (EMA arm A: 3.681, E000063); its gross is 0.905 on ordinary days (0.50 on day 0).
  R2. Sized banded book over the banded control: +5.07% (F1), "as predicted" = +4.6%..+5.6%; by third +6.0/+3.2/+6.2%.
      active_fraction 0.997; mean gross 0.654 (0.7 x 0.905 on ordinary days: this is a LOWER level than the EMA book's 0.7).
  R3. The two leaps add: sized banded about 3.95 against 3.877 for the sized EMA book (E000065), i.e. the band's lead is
      about +0.08 with or without the sizing, and the sizing's gain is about +5% with or without the band.
  Falsifier: a sized-banded gain outside +3%..+7%, or a band lead that changes by more than 0.05 when the book is sized.

### X3 - OUTCOME (evaluator, dev split)
| eval | arm | net Sharpe | turnover | gross_exposure | active_fraction | thirds | cost x0/1/2/3 |
|---|---|---|---|---|---|---|---|
| E000063 | EMA merged, gross 1 | 3.6810 | 0.2891 | 1.000 | 1.000 | 3.462/4.609/3.010 | 4.75/3.68/2.57/1.43 |
| E000065 | EMA merged, two-level 0.7 | 3.8772 | 0.2268 | 0.717 | 1.000 | 3.675/4.765/3.217 | 4.95/3.88/2.72/1.52 |
| E000090 | banded merged (cands/b_band_g100) | 3.7626 | 0.2142 | 0.910 | 1.000 | 3.484/4.572/3.268 | 4.59/3.76/2.88/1.97 |
| E000091 | banded merged, ordinary days x 0.7 (cands/b_band_g070) | 3.9454 | 0.1755 | 0.654 | 0.9973 | 3.684/4.711/3.463 | 4.79/3.95/3.01/2.01 |
Paired (delta / se / z; thirds z):
- sized banded vs banded: +0.183 / 0.035 / 5.18; 3.55, 2.50, 2.94.   -> +4.86%, predicted +5.07% (band 4.6..5.6): R2 HELD.
- banded vs EMA (gross 1): +0.082 / 0.078 / 1.05; +0.14, -0.28, +1.68. -> R1 HELD (3.763 vs predicted 3.76); band lead ~1 se.
- sized banded vs sized EMA: +0.068 / 0.074 / 0.92; +0.06, -0.44, +1.67. -> R3 HELD: the band's lead is +0.082 unsized and
  +0.068 sized (change 0.013 < 0.05); the sizing gain is +0.196 (EMA) and +0.183 (band). The two leaps ADD.
- Behaviour twins reported by the evaluator: E000090 = seat B.2's cand 6546e3aa6e9f (E000083), correlation 1.0;
  E000091 = B.2's cand f57e298ecd88 (E000088), correlation 0.99999. B.2 built the same two books independently this stage
  (not posted yet when I ran mine): an independent replication of both.
Posted: M000081 (banded control), and the sized banded book (id in the status log).
- [checkpoint r1e2-5] X3 evaluated (E000090, E000091) and posted as M000081, M000083.

### X4 - RED TEAM (brief: "the gain could be nothing more than holding less of a carrier that earns little")
(a) SIZE. Predicted before the runs, measured after: two-level 0.7 on M +5.3% / +5.33%; 0.6 +7.0% / +7.05%; 0.4 +8.55% /
    +8.63%; 0.2 +0.3% / +0.38%; banded book +5.07% / +4.86%. Not several times the prediction, and it does NOT keep rising
    below what the formula asks for: best measured level 0.4 (formula 0.43), and at 0.2 the gain is gone (z 0.07).
    Across forecasts the size moves as the formula says: +10.4% on the f03 carrier (m^2/v 0.0096), +5.3% on M (0.0327).
    -> PASS, with the plain statement that the formula IS "hold less of the weaker stream": it says how much less.
(b) THIRDS. Two-level 0.7 vs gross 1 on M: z 3.69, 3.05, 3.20. Banded: 3.55, 2.50, 2.94. -> PASS.
(c) ACCOUNTING. Done exactly in stage r1e1 (E000026 = E000010 to 17 digits); the same evaluator, not repeated.
What-if (out/sizing_whatif.txt, posted as fact M000089; DO NOT regenerate, the message carries its sha256): the gain is
+14.9% if the carrier earns half of its dev return, +2.1% if it earns 1.5 times; +1.8% if the burst leg earns half,
-2.2% at a quarter; break-even when the burst leg earns 0.375 of its dev gross return. In the last 250 dev days the
carrier's other-days net was +3.46 bp (dev average +8.12) and burst days +38.6 bp.
What the red team cannot settle on dev: the gain is arithmetic on in-sample day-type means. Whether those means hold
out of sample is the open risk; one coarse selection look cannot separate the sized book from the unsized one.

### FINALIST DECISION (before the selection look), by the rule fixed before X1
- Two-level 0.7 on M (cands/m_twostate_g070, cand_id 67efb38bd4ae, E000065): kill rule passed (+5.33%, active_fraction
  1.0), inside the Q1 band, positive in every third. Fixed K (E000067) is +0.025 +/- 0.056 above it: not 2 se -> no switch.
- Not taken: 0.6 (higher on dev, closer to the limit, a post-hoc level), the fixed-K book (gross depends on the feature
  scale), the banded books (B.2's line; twins of B.2's own candidates E000083 / E000088).
- One selection look (charter ground rule 7), although the stage budget is 2.
- [checkpoint r1e2-6] red team written, M000089 posted, finalist fixed; selection look next.

### SELECTION LOOK (one, the only one this stage)
- E000093: cands/m_twostate_g070 on the selection split: coarse score 2.5253197503 (step 0.8418; incumbent -0.8418; the
  reply's run_best_before = 1.6835), beats_incumbent_by_one_paired_se = true, health ok. Selection budget: 1 of 2 per
  stage used (round: 2 of 8). The second look is NOT used.
- It says nothing about sizing (the gross-1 arm was not taken to selection).
- [checkpoint r1e2-7] selection look done (E000093), posted as M000091.
- [checkpoint r1e2-8] posted M000095 (method: scratch/predict2.py; DO NOT modify it, the message carries its sha256)
  and M000096 (question to the director: scope of 'past returns' for scalar levels, level, form, a held-out paired test).

### What B.2 posted in this stage (read in full: M000094, M000097; reading budget now 12 of 12 used; M000093 header only)
- M000094 (dead_end): B.2's band on the merged carrier (E000083, the SAME book as my E000090: 3.7626) against the best
  single-half-life EMA (2.5; E000082, 3.6947): +1.84%, paired z 0.95, ahead in one third of three -> fails the kill rule
  of M000065; at twice the cost rate it is ahead by z 3.85.
- M000097 (result): size control. The EMA book held each ordinary day at the banded book's DAILY gross (E000085): 3.7148.
  B.2 reads: 30% of the band's lead is the smaller ordinary book (my sizing effect), 70% the trading rule (+0.048, z 0.69).
  Sized books: banded 0.7 (E000088) 3.9436 = my E000091 (3.9454) in another file; EMA at constant 0.7 with half-life 2.5
  (E000092) 3.8912, and "A07 against A +0.1966, z 5.71": B.2 REPLICATED my two-level gain (+0.1963, z 5.71) on its own
  version of the merged forecast.
- No disagreement on any number. One open point between the two lines: how much of the band's lead is LEVEL. My formula
  says a CONSTANT ordinary gross of 0.905 (the banded book's mean) is worth about +0.06 on the EMA book, i.e. most of the
  band's +0.082; B.2's daily-matched control gives +0.020. The two controls differ in one thing: following the banded
  book's gross day by day costs the EMA book turnover that a constant level does not.

### X5 - one more evaluation to settle that point; PREDICTION written before it (11:05 local)
Arm: cands/m_twostate_g0905 = the EMA merged book (my half-lives 2 / 2.75) at a constant ordinary gross of 0.905, burst 1.
F1 (interpolated between g = 1.0: 3.6810 and g = 0.9: 3.7436 of out/prediction2_before_eval.txt): 3.7405, +1.62% over
E000063. Then the banded book (E000090, 3.7626) leads its level-matched EMA book by about +0.022 (about 0.3 se): about 73%
of the band's +0.082 lead over the gross-1 EMA book is level, about 27% trading rule. Falsifier: the new arm below 3.72
(then B.2's 30% stands and my formula's reading of the band is wrong).

### X5 - OUTCOME (evaluator, dev split)
- E000098 cands/m_twostate_g0905 (EMA merged, constant ordinary gross 0.905, burst 1): 3.7407, +1.62% over E000063
  (predicted 3.7405, +1.62%); turnover 0.2688, gross_exposure 0.9103, active_fraction 1.0. Paired vs gross 1: +0.060 /
  0.009 / z 6.44 (thirds z 4.16, 3.85, 3.39).
- Banded (E000090) vs this control: +0.022 / 0.077 / z 0.28; thirds -0.043, -0.090, +0.199.
- So with a CONSTANT-level control about 73% of the band's +0.082 lead over the gross-1 EMA book is level, 27% rule.
  B.2's daily-matched control (M000097): +0.020 (se 0.023) level, +0.048 (z 0.69) rule. The 0.040 between the two level
  estimates is 1.7 of B.2's se; I did not find which difference (constant vs daily path, half-lives) accounts for it.
  Either way the rule's own lead at the actual cost rate is under 1 se. At 2x and 3x cost the band still leads
  (2.88 / 1.97 against 2.62 / 1.46).

### CLOSING ENTRY, stage r1e2
What I tried (5 experiments, 9 dev evaluations, 1 selection look; no f01 anywhere, no control run of f01, no signal from
past returns, no fit()):
- X1 the A/B of M000010 on the group's merged carrier (E000063 A, E000065 two-level 0.7, E000067 fixed K 0.7).
- X2 the location of the optimum on it (E000079 at 0.6; diagnostics E000080 at 0.4 and E000081 at 0.2).
- X3 the same sizing on B.2's banded book (E000090 banded, E000091 banded x 0.7).
- X4 red team (size, thirds; accounting from stage r1e1) and a what-if on the evaluator's series (out/sizing_whatif.txt).
- X5 a constant-level control for the band (E000098, EMA book at ordinary gross 0.905).
- One selection look: E000093, cands/m_twostate_g070, coarse 2.53, beats the incumbent, health ok.

What I learned:
1. The merged f01-free control book scores 3.681 on dev (f03 leg alone 2.516, f07*f10 leg alone 2.985).
2. Sizing passes the conjecture's kill rule again (fixed K +6.02%, two-level +5.33%) and the size is what the trip-cost
   formula said beforehand (+5.3%): HALF of the f03 carrier's +10.4%, because the merged carrier is stronger. The best
   measured level moved from 0.3 to 0.4 (formula 0.29 -> 0.43), and below it the gain disappears (+0.38% at 0.2).
   So the gain is not "any cut helps"; it is the formula's allocation between two return streams, and it is in-sample
   for the mean return of each kind of day.
3. Inside the allowed range the dev Sharpe still rises down to the limit (0.6: +7.05%); prediction (b) of M000010
   (an interior optimum) fails again. The limit now costs little (0.6 holds +7.05 of +8.63).
4. The fixed K is again not distinguishable from a constant ordinary gross (+0.025 +/- 0.056; f03: -0.037 +/- 0.040).
   Its ceiling here (sqrt(1+cv^2) = 1.011 on the ordinary-day Sharpe) is below what 1500 days can resolve.
5. The two leaps add: sizing is +0.196 on the EMA book and +0.183 on the banded book; the band's lead is +0.082 unsized,
   +0.068 sized, about 1 se either way. B.2 built the same two banded books independently (twins, correlation 1.0 and
   0.99999) and replicated the two-level gain on its own forecast (+0.1966, z 5.71).
6. Most of the band's small lead at the actual cost rate is level (constant-level control: +0.060 of +0.082); the
   trading rule's own lead is +0.022 (z 0.28) by my control and +0.048 (z 0.69) by B.2's. At 2x cost the band leads.
7. What-if: the sizing gains more if the carrier fades (+14.9% at half) and loses only if the burst leg falls below
   0.375 of its dev return. The carrier was at about 0.43 of its dev average in the last 250 dev days.
8. Cross-group (M000066, M000072): f01 books fail on the selection days; an f03 book without f05 scores 0.84 there.
   This group's f01-free books score 1.68, 1.68 and now 2.53.

Messages posted this stage (12): M000073 (merged control), M000074 (two-level 0.7, prediction vs outcome), M000075
(fixed K, kill rule), M000077 (optimum scan), M000081 (banded control), M000083 (banded sized), M000089 (fact:
what-if), M000091 (finalist on selection), M000095 (method: predict2.py), M000096 (question to the director),
M000098 (constant-level control for the band), M000101 (conjecture: sizing on held-out, p 0.75).

What I could not check:
- The sizing on held-out data: only the sized book went to selection; one coarse look cannot separate it from the
  gross-1 book of the same forecast. It needs the host's paired test (asked for in M000096).
- Whether f05's burst relation keeps its dev size after day 1499 (about 20 burst days per 355-day slice; f01 did not carry over).
- Whether f03 and f07*f10 still earn on held-out days (both faded in the last 250 dev days; a coarse score cannot be split by leg).
- Which difference (constant level against daily gross path, or the half-lives) accounts for the 0.040 between my level
  control (+0.060) and B.2's (+0.020).
- The fixed-K mechanism (gross proportional to the day's forecast): its ceiling is below the resolving power of dev.
- A forecast with a strong carrier (f01), where the formula would put the optimum above 0.5: excluded by the charter.
- B.2's solver at the merged regime (M000093): header only, reading budget was used up; I used 0.50 as B.2 fixed it.
- The turnover limit if burst days become much more frequent: by the trip arithmetic the two-level 0.7 book reaches
  turnover 0.5 at a burst frequency near 19% (dev: 5.6%; dev blocks: 3.6% to 8%). Not tested.
- The relative burst rule (3 x median of past days) has never differed from the absolute rule on dev.
- The selection reply gives no turnover or active_fraction, only health ok.

The assumption the conclusion leans on most: the mean return by kind of day keeps its dev profile out of sample, above
all that f05's burst-day relation keeps at least about 0.4 of its dev size (the break-even of M000089).

What I would do next:
a. If the director rules that scalar levels may use the book's own realised returns (M000096): an ordinary gross that
   follows the trailing day-type means through the formula (shrunk toward 0.7), tested by thirds; it is the direct
   protection against a carrier or a burst leg that changes after dev.
b. Ask the host for the held-out paired test of cands/m_twostate_g070 against cands/m_armA_norm (expected about 2.8 se
   on 355 days if the dev effect holds).
c. Keep the EMA two-level book as the group's base; the band is worth carrying only as the higher-cost variant.
d. A guard on the turnover limit for slices with many burst days, only if (b) or a later look shows it is needed.
e. Do not move the level below 0.7 without a decision (M000044, M000096): 0.6 is +0.063 (z 3.72) on dev.

Where things are (all under groups/B/seat-1; stage r1e1 files are listed in the entry above):
- cands/m_armA_norm, m_twostate_g070 (THE FINALIST, cand 67efb38bd4ae), m_fixed_g070, m_twostate_g060 / g040 / g020 /
  g0905: written by scratch/make_cands2.py from one template (MODE, G_ORD differ). Generated, never evaluated:
  m_twostate_g090, g080, g055, g030.
- cands/b_band_g100, b_band_g070: the banded arms, scratch/make_cands3.py (B.2's band code inside).
- scratch/predict2.py (posted as method M000095: do NOT modify), scratch/daytype2.py, scratch/whatif.py,
  scratch/sdt.sh (paired tests; takes the seat key from the environment variable SWKEY, never from a file),
  scratch/mk_whatif_msg.py, scratch/chk.py.
- out/prediction2_before_eval.txt (10:37, before E000063), out/prediction2_calibration_f03.txt,
  out/prediction3_banded_before_eval.txt (10:45, before E000090), out/eval_*.json (replies), out/sdt_*.txt,
  out/merged_daytype_dispersion.txt, out/sizing_whatif.txt (posted with its sha256 in M000089: do NOT regenerate),
  out/evaluator_replies_summary_r1e2*.txt, out/ledger_evals_r1e2.json. Files starting with an underscore in out/ are
  working copies of blackboard searches and reads.
- msgs/r2_m*.json: the JSON of every message posted this stage.

### Status log (r1e2, final)
- [checkpoint r1e2-9] X5 evaluated (E000098) and posted as M000098; conjecture M000101 posted.
- [closed] stage r1e2 complete for this seat.
- [after closing] B.2 posted M000103 (header only, reading budget used up): a timing red team of the merged two-level
  book (B.2's copy of the book of M000091): with one more day of lag the slow legs lose a little and the burst leg loses
  everything (E000099, 2.2058). Read it in full at the start of the next stage. All 12 of this stage's messages are on
  the board with no verdicts (checked 11:15 local).
