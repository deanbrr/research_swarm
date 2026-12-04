# NOTEBOOK seat I.5 (independent arm, round 1, stage "ind")

Angle: co-investment selection, sponsor stakes and conduct.

## Orientation (from PROBLEM.md, CANDIDATE.md, FIELD_NOTES.md, RESEARCH_NOTES.md)

- Target: P(loss) per deal; score = negative Brier; incumbent = running loss rate of known outcomes.
- Dev = train years 5-14 (374 deals), walk-forward when the candidate learns from `history` only.
  At dev start 17 outcomes are known; at selection start 577. So dev understates what learning
  from data can do on selection; priors matter more on dev than on selection.
- `fit(train)` sees outcomes of years 0-14 = in-sample on dev. A history-only learner has the same
  information on selection (history then holds all of train) and is honest on dev. => build
  history-only (no fit), carry note priors as constants in code.
- Outcomes within a decision year are dependent (vintage effect). Gate clusters by year.
- `add_ons` (N06) is recorded after the decision: not available for current deals. Do not use.
- Notes with weak samples: N02 (64 deals, OR 2.5/doubling), N12 (48 deals), N04 (growth
  investments, other population), N05 (three sectors only), N08 (survey), N10 (nothing held fixed).
  Notes with stronger design: N01, N09 (2,300 deals, controls), N03 (3,100), N07 (2,700), N11 (2,900).

## Field-note checks to run on the public table (labelled years 0-14, 570 deals)

1. Breadth vs loss within bands of deal_to_fund_ratio; window (days_to_decide) within auction_rounds.
2. gp_commitment: values per sponsor (does it vary within sponsor?); loss below/at/above modal value.
3. response_days: relative to the sponsor's own earlier median vs absolute; no-request share by year.
4. Missing flags ("not reported" = sponsor's silence): rollover, growth, margin, concentration, tenure.
5. fee_terms, site_visits, board_seats, data_room_size, deck_pages: no prior, look only.

## Plan (about 12 dev evals)

- Offline: tabulations and logistic fits on labelled rows (facts about the data, no scores).
- Evals: (a) notes-only prior model (no learning), (b) drop notes that fail checks, (c) Bayesian
  logistic with note priors updated walk-forward from history, (d) ablations of the angle's terms,
  (e) year/vintage level handling. One change at a time.

## Log

### explore1 (explore1.py -> explore1.txt), labelled rows = 570, loss rate 0.314
- Yearly loss rate ranges 0.162 (y7) to 0.476 (y6): vintage noise is large (n about 40 a year).
- Raw: breadth 1-2 about 0.24, 6+ about 0.45 and up (N02 sign holds raw; size to check).
- Raw: first-time sponsors (quartile NaN) lose 0.375 vs 0.314 overall: N04 (OR 0.7) has the wrong sign here.
- Raw: quartile 1..4 = 0.194, 0.294, 0.365, 0.317 (N03 sign holds, not monotone at 4).
- Raw: auction_rounds 1/2/3 = 0.268/0.317/0.365; fee_terms 0/1/2 = 0.290/0.348/0.293 (no order).
- board_seats flat (0.308/0.321/0.311). site_visits no order.
- Missing: response_days 31.6%, customer_concentration 42.7%, ceo_tenure 11.9%, rollover 6.5%, growth 5.2%, margin 3.5%, quartile 21.9%.
- 106 sponsors, median 5 deals each, max 64.

### explore2 (explore2.py -> explore2.txt): the field-note checks
- 1a breadth within dfr bands: HOLDS. corr(log2 breadth, dfr) = -0.011 (no size confound). In all four
  dfr bands breadth 8+ loses more (0.600/0.381/0.667/0.600) than breadth 1-2 (0.130/0.328/0.267/0.190).
- dfr alone: flat (0.281 at 10-12.5%, 0.417 at 12.5-15%, 0.333 at 15-20%, 0.250 above; n small). N11 not visible raw.
- 1b window within auction_rounds: no steady gradient; only 30+ days stands out (0.148, n=54). Weak.
- 2 gp_commitment varies WITHIN sponsor (median 6 distinct values, within-sponsor sd of log2 0.705 vs 0.856 overall):
  sample = deals, not sponsors. Loss: gp<1 0.471 (n70), 1-4 about 0.30-0.35, gp>=4 0.153 (n72). N12 sign holds raw,
  against the field notes' "strong prior at zero".
- 3 response_days: 1-2d 0.200, 3-6d about 0.33, 7-9d 0.370, 10-14d 0.446, 15+ 0.366. No request 0.227 vs request 0.356.
  Sponsor's own norm adds nothing: corr with loss 0.142 absolute, 0.125 relative to own earlier median,
  -0.013 for the sponsor median itself (219 rows). Use absolute log2(days/6).
- 4 missing flags: NO consistent "silence = bad": rollover missing 0.200 (n35), margin missing 0.217 (n23),
  growth missing 0.424 (n33), tenure missing 0.385 (n65), concentration missing 0.302 (n245). Count of missing: flat.
- 5 leverage quintiles 0.255 -> 0.372; log(entry/sector median) quintiles 0.228 -> 0.412; rollover not monotone;
  data_room, deck_pages, tenure, age, employees, margin, growth: flat.

### explore3 (explore3.py -> explore3.txt): joint logit on 570 labelled rows, coef (se) vs note log-OR
- N01 resp log2(days/6): 0.099 (0.135) vs 0.405 -> 2.26 se below the note. Weak here.
- N09 no_request: -0.560 (0.223) vs -0.431 -> holds.
- N02 log2 breadth: 0.370 (0.114) vs 0.916 -> sign holds (z 3.26), size about 40% of the note.
- N03 quartile step: 0.181 (0.103) vs 0.263 -> holds.
- N04 first_time (vs top quartile): +0.514 (0.277) vs -0.357 -> wrong sign here (3.14 se away).
- N05 leverage: 0.175 (0.099) vs 0.405 overall; split: 0.456 (0.168) in sectors 1,4,6 (the note's sample), 0.013 (0.125) elsewhere.
- N07 premium per 25%: 0.291 (0.104) vs 0.336 -> holds.
- N08 rollover per 10 pts: +0.031 (0.054) vs -0.223 -> fails (4.67 se away).
- N10 window per halving: 0.015 (0.151) vs 0.336 -> fails (2.13 se away).
- N11 dfr excess per 5 pts: 0.005 (0.261) vs 0.470 -> not visible, wide se.
- N12 log2 gp: -0.420 (0.114) vs -0.799 -> sign holds (z -3.70), size about half.
- Extras (fee_terms, site_visits, board_seats, data room, deck, growth, margin, concentration, tenure, age,
  employees, region, missing flags): none beyond 1.7 se. auction_rounds 0.204 (0.142).
- Sector dummies: dLL 6.5 for 7 df; business services -1.33 (0.43) vs software.
- Year fixed effects: dLL 13.05 for 14 df (vintage effect present, unknown at decision time).
- Shape: gp, breadth linear in log2 is fine; breadth x dfr_excess 0.761 (0.364) one of 8 looks, ignore.

### explore4 (explore4.py -> explore4.txt)
- Conduct fields are correlated: corr(log2 resp days, short window) 0.568; breadth-short window 0.344; resp-breadth 0.312.
  So N10 (window, "nothing held fixed") is confounded with breadth and response time: its joint coefficient is 0.015.
  Window loads most on the common factor yet has no joint effect -> loss follows breadth itself, not a common "pressure" factor.
- no_request goes with established sponsors (corr with first_time -0.225).
- Sponsor's earlier record (shrunk earlier residual mean): z -0.50, nothing. ANOVA residuals by sponsor p=0.156.
- ANOVA of residuals: by year p=0.029, by sector p=0.075. Yearly residual lag-1 autocorr -0.435 (no persistence to use).
- log(multiple) as target: OLS t-stats are larger than logit z for quartile (-4.06 vs 1.81), premium (-3.77 vs 2.81),
  first_time (-2.85 vs 1.92), resp (-1.83 vs 0.87); same signs everywhere; R2 0.150, resid sd 0.657, excess kurtosis 1.8
  (logistic has 1.2). OLS coef x about -2.6 reproduces the logit coefs -> a latent-threshold reading is plausible and
  the multiple carries more information per deal than the loss flag. Candidate family "LM" to test against "LG".
- Stability early (y0-7) vs late (y8-14): leverage -0.049 (0.143) vs 0.448 (0.150); no_request -0.867 vs -0.157;
  gp -0.430 vs -0.470 (stable); breadth 0.468 vs 0.261; premium 0.270 vs 0.322 (stable).
- add_ons (post-decision) corr with loss -0.373: strong but unusable for current deals (not in `current`).

### Decisions so far
- Build history-only walk-forward learners (no fit): honest on dev, same information on selection.
- Two families: LG = Bayesian logistic with note priors; LM = Bayesian linear on log multiple, logistic link.
- Prior means/sds set from the notes' designs (a priori), on the logit scale:
  resp 0.405 sd .15 | no_request -0.431 sd .15 | breadth 0.30 sd .30 (N02 shrunk hard) | quartile 0.263 sd .10 |
  first_time 0 sd .40 (N04 other population; coded against the average quartile) | leverage 0.405 sd .15 |
  premium 0.336 sd .10 | rollover -0.10 sd .15 | window 0.10 sd .20 | dfr excess 0.47 sd .15 | gp -0.20 sd .30.

### explore5 (explore5.py -> explore5.txt)
- Inside loss groups the multiple still moves with the terms (winners: quartile t -3.86, premium t -2.32; losers:
  resp t -1.77, gp t 1.86), sizes in line with a latent-threshold model -> log multiple is a legitimate richer target.
- With first_time coded against the average quartile: -0.050 (t -0.76) on log multiple. N04 predicts about +0.13. Fails.
- Residual of log multiple: sd 0.650, tails between normal and logistic (KS p 0.002 normal, 0.039 logistic);
  logistic scale = sd*sqrt(3)/pi = 0.358. Leverage raises residual variance (t 2.24) -> LM may understate leverage.
- Year-effect sd in log multiple about 0.115 (within-year sd 0.640).
- Leverage slope on log multiple: N05 sectors late -0.179 (t -2.91), N05 sectors early -0.002, others early +0.023,
  others late -0.060. Per sector: 1 -0.126, 2 -0.107, 4 -0.118, 5 -0.097, 6 -0.030, 0 -0.042, 3 +0.112, 7 +0.098.
  Not separable between "sector-specific" and "time-varying". Treatment: leverage in N05 sectors prior 0.405 sd .15;
  other sectors prior 0.20 sd .20.
- Sector means of OLS residual: 0 -0.169, 1 -0.147, 3 +0.153, 5 +0.225; ANOVA p 0.0056. Check persistence next.

### explore6 (explore6.py -> explore6.txt)
- 44 extra terms added one at a time to the note-term OLS on log multiple: none reaches |t| >= 2
  (fee_terms==0 t 1.84, window>=30 t 1.81, concentration t -1.58, board_seats t -1.35, site_visits t 0.27,
  data room t -0.48, deck t 0.49, all missing flags |t| < 1.5). The angle's no-note fields carry nothing visible.
- Sector effects persist: corr of sector residual means years 0-7 vs 8-14 = 0.899 (thirds 0.633/0.467/0.550).
  Staples (+0.231) and business services (+0.156) better, software (-0.168) and industrials (-0.148) worse.
  -> shrunk sector effects are worth one experiment.
- Logit-equivalent OLS coefs (leverage split): resp 0.198, no_request -0.449, breadth 0.300, quartile 0.326,
  first_time 0.160, lev N05 sectors 0.270, lev others 0.038, premium 0.311, rollover +0.041, window 0.087,
  dfr 0.098, gp -0.346.

### Candidate design (template tmpl.py, built into cands/<name>/candidate.py by build.py)
- history-only; features centred on all offered deals so far; intercept prior logit(0.30) sd 0.5 (PROBLEM.md: constant scores about -0.21).
- LG: MAP logistic with Gaussian priors, Laplace predictive. LM: Bayesian linear on log multiple, p = sigmoid(-mu/s),
  s = resid sd*sqrt(3)/pi (prior s0 0.36, 10 pseudo-obs). AVG: mean of the two logits. STATIC = LG with sd 1e-4.

## Dev evals (stage ind). Incumbent dev score -0.2132940604 (from SW state).
- E000004 c01_face_static (11 notes at face value, only the intercept learned): score -0.210770 se 0.011918,
  auc 0.6892, calibration slope 0.456 (far too extreme), mean p 0.2896. Ranking is informative, sizes are not.
- E000005 c02_lg (LG, a-priori priors, leverage split): score -0.193259 se 0.008228, auc 0.6955, cal slope 0.916, mean p 0.3050.
- E000006 c03_lm (LM, same priors): score -0.192293 se 0.006820, auc 0.6999, cal slope 0.951, intercept -0.141, mean p 0.3289 (level too high; loss rate 0.3075).
- E000007 c04_avg (mean of both log-odds): score -0.192353 se 0.007344, auc 0.6994, cal slope 0.946, mean p 0.3165.
  All three about +0.020 over the incumbent; LG vs LM vs AVG differ by 0.001 (inside noise). Base for ablations: AVG.

### Paired comparisons from the evaluator's series files (pair.py -> pair_01.txt), year-clustered se
- NOTE: -0.2132940604 in `SW state` is the incumbent on the SELECTION split. On dev the incumbent is E000001/E000002.
- E000004 (face static) minus incumbent E000001: +0.006307, cluster se 0.018839 (t 0.33).
- E000005 (LG) minus incumbent: +0.023818, cluster se 0.012025 (t 1.98), ahead in 8 of 10 years.
- E000006 (LM) minus incumbent: +0.024784, cluster se 0.015020 (t 1.65). E000007 (AVG): +0.024723, se 0.013551 (t 1.82).
- LM minus LG +0.000966 (se 0.003548); AVG minus LG +0.000906 (se 0.001844). Families are not separable on dev.
- Yearly pattern: big gain in year 6 (+0.10..+0.13), loss in year 12 (-0.05): partly LEVEL (base-rate prior 0.30 while the
  incumbent's early running rate was low). That part will not carry to selection, where 577+ outcomes fix the level.
- E000008 c05_avg_sector (AVG + 8 sector effects, prior sd 0.30): score -0.190267 se 0.007642, auc 0.7100, cal slope 0.971.
  Paired vs E000007: +0.002087, cluster se 0.000859 (t 2.43), ahead in 9 of 10 years. KEEP sector effects.
- E000009 c06_avg_missflags (AVG + 5 not-reported flags, prior +0.10 sd 0.20): score -0.192651. Paired vs E000007: -0.000297
  (cluster se 0.000424). DEAD END: the notes' "silence = bad" does not show.
- E000010 c07_avg_conduct (AVG + fee_terms, site_visits, board_seats, data room, deck; prior 0 sd 0.15): score -0.192420.
  Paired vs E000007: -0.000066 (cluster se 0.000885). DEAD END.
- Posted M000001-M000012 (facts f1-f5, results r1-r5, dead ends d1-d2; files in msgs/).
- Decided NOT to add a level calibration to LM: at n=570 the logistic link reproduces the overall rate (0.313 vs 0.314);
  LM's high dev level comes from the early years and was rewarded by year 6 (loss rate 0.476) by luck.
- Next (base = c05_avg_sector, E000008): c15 zero prior means, c16 pruned (no window, no rollover), c17 common leverage, c18 wide priors.
- E000011 c15_avg_sector_zero (all note prior means 0, sd 0.30): score -0.201024, auc 0.6584. Paired vs E000008: -0.010757,
  cluster se 0.004509 (t -2.39). The note-centred means are worth about 0.011 on dev; the yearly differences are
  -0.0095 -0.0380 -0.0056 -0.0249 -0.0105 in years 5-9 and +0.0037 -0.0160 +0.0108 +0.0006 -0.0069 in years 10-14:
  the advantage is in the data-poor years; with 200+ outcomes the two are close. Expect less from the priors on selection.
- E000012 c16_avg_sector_pruned (no window, no rollover): score -0.189698, auc 0.7100, cal slope 0.984.
  Paired vs E000008: +0.000569, cluster se 0.000995 (t 0.57). Neutral; simpler. Paired vs incumbent: +0.027379, cluster se 0.013613 (t 2.01).
- Offline note: quartile's OLS t (-4.06) is far above its logit z (1.81): the sponsor quartile moves the size of wins more than
  the chance of a loss, so LM overstates it for loss. Model risk of LM; AVG halves it. Keep AVG.
- E000013 c17_avg_sector_levcommon (one leverage term, prior 0.405 sd 0.15, instead of the N05-sector split): score -0.192187.
- E000014 c18_avg_sector_wide (note-term prior sds doubled): score -0.192887, cal slope 0.902.
  Paired numbers in pair_04.txt.
- Paired (pair_04.txt): common leverage vs split -0.001920 (cluster se 0.001210); wide priors vs base -0.002620 (cluster se 0.001773);
  pruned+sector (E000012) vs plain AVG (E000007) +0.002655 (cluster se 0.001349).
- FINAL = cands/final_avg_sector_pruned/candidate.py: AVG family, 10 note terms (no window, no rollover), 8 sector effects,
  plus inert guards (non-finite inputs go to the centre, premium clipped to +-8 units, non-finite output falls back to the
  known loss rate). check_final.txt: identical probabilities to c16 on the public quarters (max abs difference 0).
- E000015 final_avg_sector_pruned: score -0.189698 se 0.008174, auc 0.7100, cal slope 0.984 (behaviour twin of E000012, correlation 1.0).
- RED-TEAM (is the dev gain level or skill?): E000016 ctl_level_only (same machinery, no terms): score -0.215063, auc 0.4948.
  pair_05.txt: control minus incumbent +0.002014 (cluster se 0.002985); final minus control +0.025365 (cluster se 0.011487, t 2.21);
  final minus incumbent +0.027379 (cluster se 0.013613, t 2.01). So about 0.002 of the dev gain is level, 0.025 is the terms.
  Year 12 (28 deals, loss rate 0.179) is the one bad year for the terms: -0.0578.

### Deal mix by year (yearmix.txt, drift.txt): facts, no scores
- Final candidate's mean probability by year vs the running loss rate: close in years 8-11 (0.313-0.348 vs 0.304-0.337),
  above it from year 12 on (0.399, 0.379, 0.361, 0.351, 0.332, 0.282, 0.378, 0.353 vs about 0.317).
  Realised loss rates of years 12-14: 0.179, 0.308, 0.333.
- Cause: the sponsor quartile mix worsens (mean quartile-1 among established sponsors about 1.0-1.5 in years 3-10,
  1.6-2.1 from year 11; trend t 4.19) and first-time share falls (0.08 in years 16-19). Response time has year-level
  shifts (F p 0.0011). Sector medians fall to 9.4-10 in years 17-19.
- Not resolvable on 10 dev years whether the between-year part of the prediction is informative (corr 0.174 with the
  realised year deviations). Kept: the model is deal-level and the notes are stated in absolute terms. This is the top risk
  on later data: a level 0.04-0.05 above the running rate costs about 0.002 if the quartile shift does not show up in losses.

### Finalist -> selection split (1 look)
- E000017 final_avg_sector_pruned on SELECTION: valid, health ok, coarse score -0.1932977423 (bucket step 0.006665; incumbent
  -0.2132940604), beats_incumbent_by_one_paired_se = true. One of two looks used; no second finalist, no tuning on it.
- Posted M000013-M000020 (r6 zero means, r7 pruned, d3 common leverage, d4 wide priors, r8 red-team control, f6 log multiple,
  f7 drift, d5 sponsor record) and the FINALIST message M000021 (evidence E000017, selection).

## Close of stage "ind" (round 1)
**Tried (13 dev evals E000004-E000016, 1 selection look E000017):** notes at face value (static); Bayesian logistic with
note-centred priors (LG); Bayesian linear on log multiple with logistic link (LM); their average (AVG); + sector effects;
+ not-reported flags; + conduct fields; zero prior means; pruned (no window, no rollover); common leverage; wide priors;
final; level-only control.
**Learned:**
- From the angle, what survives: syndicate breadth (sign, about 0.3-0.37 per doubling, not 0.916), gp commitment (sign, about
  -0.35 to -0.42 per doubling, against the field notes' prior at zero), no request (N09 at face value), response days as
  absolute log2 days (weak here, kept through the N01 prior). What does not: decision window (confounded with breadth and
  response time), management rollover, sponsor's own response norm, not-reported flags, fee terms, site visits, board seats,
  data room, deck pages.
- Outside the angle: quartile (N03), premium (N07) hold; N04 has the wrong sign; N05 holds in its sample sectors; N11 not visible.
- The notes at face value are badly calibrated (slope 0.456); credibility-weighted priors + learning give slope 0.98.
- The dev gain is the terms, not the level (control E000016).
**Not checked / open:**
- Whether N01 and N11 hold at stated size (about 2 se below the note in the public table).
- Whether the between-year shift of the prediction (quartile mix worsening from year 11) is matched by losses.
- Leverage: sector-specific or time-varying (not separable).
- LM's link on later data; AVG weights (0.5/0.5) were not tuned.
- The prior means for breadth (0.30) and gp (-0.20) were set after seeing the joint logit on labelled rows, so dev scores
  of the note-prior models are mildly optimistic; the selection look is the clean one.
**Would do next:** test within-year centring of the terms against the absolute form; a paired test of LG vs LM on a fresh slice;
check the level in years 15-19 as their outcomes arrive.
**Code:** tmpl.py + build.py -> cands/<name>/candidate.py; final = cands/final_avg_sector_pruned/candidate.py; analyses
explore1-6.py, drift.py, yearmix.py; paired comparisons pair.py -> pair_0*.txt; messages msgs/*.json.
