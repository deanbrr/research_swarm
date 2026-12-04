# NOTEBOOK seat I.7 (independent arm, round 1, stage "ind")

Field: weather and climate forecast verification. Work alone; private blackboard.

## Orientation (taken from PROBLEM.md, CANDIDATE.md, FIELD_NOTES.md, RESEARCH_NOTES.md)

- Target: P(loss) per deal; score = -(p-loss)^2 mean. Incumbent = running loss rate of known outcomes.
- Dev = "train", decision years 5-14 (374 deals). A candidate that learns from `history` only is
  walk-forward on dev. `fit` sees dev outcomes -> in-sample. Selection = 12 later years; fit there
  sees 570 outcomes (years 0-14), history at first selection quarter has 577 known.
- Gate: one-sided paired test, year = cluster, 12 clusters, needs t >= ~1.8 AND gain > 0.002.
- Placebo control: outcomes redrawn from incumbent's rule; a significant gain there refutes.
- Research notes: N01 response_days OR 1.5/doubling vs 6d (n=2300, multivariate);
  N02 syndicate_breadth OR 2.5/doubling (n=64, suspicious); N03 sponsor quartile OR 2.2 bottom vs top
  (n=3100); N04 first-time sponsor OR 0.7 (n=410, minority growth = other population);
  N05 leverage OR 1.5/turn (n=880, 3 sectors only: industrials, cons. discr., energy&materials);
  N06 add_ons (post-outcome, not usable at decision time); N07 entry premium OR 1.4 per +25%
  (n=2700, multivariate); N08 mgmt rollover OR 0.8 per 10pts (n=520, survey);
  N09 no info request OR 0.65 (n=2300); N10 days_to_decide OR 1.4 per halving (n=1150, univariate,
  maybe confounded); N11 deal_to_fund OR 1.6 per 5pts between 10% and 20% (n=2900, multivariate);
  N12 gp_commitment OR 0.45/doubling (n=48, suspicious).

## Field-note methods to test (what each needs in order to carry over)

1. Damping by reliability slope: p = r + a*d, best a = b (slope of loss-r on d out of sample).
   Needs: straight, stable reliability line. Check: walk-forward years 5-14, regress loss-r on d,
   year clusters, compare b with 1/2.
2. Paired yearly sums, centred departures: G_year = sum[2d(loss-r) - d^2]; t = sqrt(n)*mean/sd.
   Needs: independent yearly gains; year's shared shock cancels if sum of d in a year ~ 0.
   Check: ten yearly G, t, count positive, sum d per year.
3. No-skill null for the whole pipeline: shuffle loss within year, rerun selection+fit; real dev
   gain must beat 95th percentile. Fix cue list + signs from large-sample notes before reading
   outcomes; let outcomes set one damping factor.
4. Cautions: drifting base rate (window choice not justified by 15 yearly rates); pooled base rates
   (check gain against each year's own rate); level learned from scored period (score fit-based
   candidates from history only); binned REL/RES bias.

## Plan (written before computing)

E0. Baseline reproduction on dev (incumbent) to get the exact reference and per-unit file format.
E1. Prior-only candidate: log-odds offsets from the large-sample multivariate notes
    (N01, N03, N07, N09, N11) added to logit of running rate, centred, no damping (a=1).
    Hypothesis: note-coded cues have b > 1/2 out of sample. Would change my mind: b < 1/2 or gain < 0.
E2. Same with one damping factor learned from history (walk-forward slope b, shrunk).
E3. Offline (public table, not a score): per-cue check of each note against years 0-14;
    within-year shuffle null for any data-driven choice.
E4. Variants: add the smaller-sample notes (N05, N10, N08, N04) one at a time; data-fitted ridge
    logistic on history with note priors as the shrinkage target.

## Offline check of the notes on the public table (explore2.py -> explore2.txt), 570 resolved deals, year FE

One cue at a time (coef, se) against the claim (log-odds per note unit):
- N01 log2(resp/6): +0.189 (0.122) vs +0.405; joint +0.082 (0.143). Weaker than claimed.
- N09 resp missing: -0.633 (0.212) vs -0.431. Holds.
- N03 quartile step: +0.227 (0.101) vs +0.263. Holds.
- N04 quartile missing: +0.414 (0.214) vs -0.357. OPPOSITE SIGN here (note sample = minority growth).
- N05 leverage: +0.258 (0.095) vs +0.405; in sectors 1,4,6 (the note's sample): +0.472 (0.163);
  other sectors +0.143 (0.119). Looks sector-specific as the note's sample says.
- N07 premium/0.25: +0.400 (0.104) vs +0.336. Holds.
- N08 rollover/10: +0.032 (0.053) vs -0.223. Not there (note = practitioner survey).
- N10 -log2(days/15): +0.225 (0.124) alone, +0.003 (0.157) jointly. Confounded (note says univariate).
- N11 clip((dtf-.10)/.05,0,2): +0.068 (0.257) vs +0.470. Not visible; low power (cue sd 0.37).
- N02 log2(synd/2): +0.390 (0.103) vs +0.916 (n=64). Present at under half the claimed size.
- N12 log2(gp/2): -0.418 (0.111) vs -0.799 (n=48). Present at about half the claimed size.
- Others: entry_multiple z=+4.6 (level, alone), sector_median_multiple z=+2.4, sector 3 z=-2.8,
  sector 0 z=+1.9, auction_rounds z=+1.6. Everything else |z|<1.6.
Yearly loss rate years 0-14 ranges 0.16 to 0.48 (n about 38/yr): large shared year shock.

Decision so far: the notes cannot be taken at face value cue by cue (N04 sign, N08, N10, N11),
so "prior-only + one damping factor" has per-cue miscalibration that one factor cannot repair.
Candidates to compare on dev: (A) prior-only large-sample notes + one damping slope;
(B) per-cue Bayesian update toward data from history (walk-forward), then the damping slope.

## More offline checks (explore3.txt, explore4.txt)

- Cues vary mostly within sponsor (86-88% of variance within sponsor) -> N02/N12 z's are not a
  sponsor-cluster artefact. Sponsor's own earlier resolved record: no signal (z=-0.13, n=132).
- Halves (years 0-7 vs 8-14), joint model: N12 stable (-0.46, -0.46); N07 stable (+0.31, +0.36);
  N02 +0.47 / +0.26; N09 -0.81 / -0.14; N05 in sectors 1,4,6: -0.02 / +0.87 (unstable, z of the
  difference about 2.3; one of 11 cues).
- Premium vs level: with year FE, log entry +0.384 (0.098), log sector median -0.001 (0.188).
  Sector median has a market-wide year component (between-year variance share 0.30); corr of
  yearly loss rate with yearly mean sector median = -0.20 (15 years). Keep the premium form (N07).
- deal_to_fund bins >=0.10: loss rates 0.281 (n=64), 0.417 (24), 0.333 (21), 0.250 (8): N11's
  hinge is not visible, low power.
- Between-year share of cue variance (chance level 0.025): quartile 0.09, log2 resp 0.08,
  quartile-missing 0.07, others <=0.034. Quartile mean drifts up (2.3 -> 2.9).
  => centring departures on a trailing window is cheap insurance (field note 2).
- Lag-1 autocorrelation of yearly loss rate -0.66 (15 years); unusable at a 5-year outcome lag.
- Non-note cues screened one at a time (about 35 tests): largest |z| 2.8 (sector 3), 2.4 (sector
  median), 1.9 (sector 0). Within what 35 null tests give -> cue list stays the notes' cues.

## Design decision (before building)

Candidate family "notes as priors, history as data, one damping slope":
 1. cues coded as the notes define them (N01,N02,N03,N04,N05,N07,N08,N09,N10,N11,N12; N06 is
    post-outcome and unusable);
 2. MAP logistic on the outcomes known in `history` with a Gaussian prior centred on each note's
    log-odds; prior sd by a-priori credibility class of the note (sample size, same population,
    multivariate or not);
 3. intercept set so the mean forecast over a trailing window of deals equals the running rate r
    (centred departures);
 4. p = r + a*(p_model - r), a from a prequential replay inside the candidate (slope of loss-r on
    d over quarters whose outcomes are known), shrunk to a prior value.
Regime caveat: dev walk-forward has 17..395 known outcomes (prior-dominated); selection has
577..~1040 (data-dominated). Dev alone cannot rank variants for the selection regime; a
leave-years-out replay on the public table (history = other years) is the offline diagnostic
for that regime. Offline numbers are diagnostics, never reported as scores.

## Offline replay 1 (replay.py cand_base.py -> replay1.txt). Diagnostics on the public table, NOT scores.

gain = Brier(running rate) - Brier(candidate); b = slope of (loss - r) on d, year-clustered se.
Walk-forward years 5-14 (n=374) | block-CV 5x3 years, ~456 known outcomes (n=570):
- V1 notes at face value, 5 large-sample notes, a=1:  gain +0.0088, b 0.83 (0.22), t 1.51 | +0.0079, b 0.77 (0.14), t 1.87
- V2 = V1 + leave-one-year-out damping:               gain +0.0082, b 0.94, t 1.72        | +0.0078, b 0.89, t 2.31
- V3a all 11 notes at face value, a=1:                gain +0.0034, b 0.53 (0.15), t 0.20 | -0.0025, b 0.48 (0.11), t -0.20
- V3 = V3a + damping:                                 gain +0.0136, b 0.78, t 1.18        | +0.0112, b 0.78, t 1.54
- V4 MAP (notes as priors, data update), a=1:         gain +0.0183, b 0.75 (0.18), t 1.34 | +0.0162, b 0.78 (0.15), t 1.86
- V5 = V4 + damping:                                  gain +0.0190, b 0.90, t 1.69        | +0.0165, b 0.93, t 2.35
- V6 ridge to zero (notes ignored) + damping:         gain +0.0074, t 1.50                | +0.0139, b 1.01, t 2.36
Reading: (1) the reliability-slope algebra holds: all-notes-at-face-value has b about 1/2 and a
gain about 0, as (2b-1)S says; (2) damping by the LOYO slope leaves the gain about unchanged and
raises the yearly t (1.34->1.69, 1.86->2.35), as field note 2 says; (3) note priors are worth
+0.0116 early (few outcomes) and +0.0026 at ~456 outcomes over ridge-to-zero.
Yearly sum of d (V5): within +-1.9 with ~38 deals a year; year-shock term 2u*sum(d) is about 0.14
against sd(G) about 1.1, so stricter centring cannot move t much here.

## Evaluator runs so far (dev; incumbent dev evaluation by the host = E000001, -0.217077)

| eval | candidate | dev score | paired gain vs E000001 | t over 10 years | cal. slope (logit) |
|---|---|---|---|---|---|
| E000004 | v5_map_loyo (notes as priors + data + LOYO damping) | -0.198059 | +0.019018 | +1.690 (7/10) | 0.726 |
| E000005 | v1_prior_A (5 large-sample notes at face value) | -0.208295 | +0.008782 | +1.507 (7/10) | 0.646 |
| E000006 | v4_map_nodamp (as v5, a=1) | -0.198747 | +0.018330 | +1.339 (6/10) | 0.621 |
| E000007 | v3a_prior_all (all notes at face value) | -0.213649 | +0.003428 | +0.201 (6/10) | 0.435 |
| E000008 | v6_ridge0_loyo (prior mean 0) | -0.209648 | +0.007428 | +1.497 (5/10) | 0.630 |
(paired numbers from pairs.py on the evaluator's series files -> pairs1.txt). Offline replay
reproduces all five scores to the last digit, so the replay protocol is the evaluator's.
NOTE: `state` shows baseline_public_score -0.2132940604; that is not the incumbent's dev score
(-0.217077 in E000001's series), presumably its selection-split reference.

Posted: M000001 (fact: notes vs table), M000002 (result E000004), M000003 (dead end E000007).

## Next (pre-registered refinements, offline block-CV + walk-forward, adopt only if both regimes agree
## or there is an a-priori reason)
R1 small-sample notes (N02, N12) prior mean halved (screening / winner's curse, field note 3)
R2 cap_a 200 / 800      R3 a_scale 0.85, a_max 1.25, a0 0.8     R4 sector random effects
R5 centring window 4 / 16 / all      R6 log sector median as an extra cue (prior 0)
Then: within-year shuffle null of the whole pipeline (field note 3), within-year gain (Hamill-Juras).

## Offline replay 2: refinements (replay2.py -> replay2.txt). Diagnostics, NOT scores.

gain walk-forward | block-CV (t over years):
- V5 reference            +0.01902 (1.69) | +0.01649 (2.35)
- R1 N02/N12 means halved +0.02028 (2.19) | +0.01622 (2.43)   helps the early regime only
- R2 cap_a 200 / 800      +0.01814, +0.01945 | +0.01628, +0.01652   flat -> keep 400
- R3a a_scale 0.85        +0.01921 (2.01) | +0.01647 (2.77)   same gain, higher t (as field note 2 predicts)
- R3b a_max 1.25          no change (a never above 1)      R3c a0 0.8: +0.01934 | +0.01652
- R4 sector effects n=400 +0.02063 (1.77) | +0.01949 (2.67); n=1000 +0.01994 | +0.01856
- R5 window 4 / 16 / all  +0.01787, +0.01978, +0.01907 | +0.01454, +0.01609, +0.01592 -> keep 8
- R6 log sector median    +0.01953 | +0.01626 -> leave out
Damping factor a: walk-forward 1.00 (no information yet) -> 0.68..0.86; block-CV 0.73..0.85.
Undamped b about 0.78 at ~456 outcomes = V/(V + k*UNC/m) with V 0.02, k 12, m 456 (field note 1's
derived formula gives 0.78). So the damping factor is doing what the note says it should.

Decisions:
- adopt R1 (ss_discount 0.5): field note 3 called N02/N12 screened before I looked; neutral later.
- adopt a_scale 0.9 ("cautious estimate of b": gain flat, t up).
- sector effects: the choice came out of my own screen of ~20 non-note fields (sector 3 z=-2.83),
  so its block-CV gain (+0.0030) may be the DelSole-Shukla artefact. Decide by a null in which
  the screen is repeated: best of 20 random 8-level factors (null_sector.py, running).
- whole-pipeline null (within-year shuffle, 300 draws) running: null_pipeline.py.

## Whole-pipeline null (null_pipeline.txt) and Hamill-Juras check (explore6.txt). Diagnostics, NOT scores.

- Outcomes shuffled within decision year, 300 draws, walk-forward replay of cand_base with
  ss_discount 0.5, a_scale 0.9: null gain mean -0.003255, sd 0.003007, p95 +0.000857, p99 +0.002857,
  max +0.004495. Real gain +0.019968 exceeds 300 of 300; real t over years +2.385 exceeds 300 of
  300 (null max +1.903). The pipeline does not manufacture its gain.
  (Not inside the null: my own two offline choices ss_discount and a_scale, worth about 0.001.)
- Gain against each year's own loss rate with departures re-centred inside the year: +0.020780
  (pooled reference: +0.019968). Between-year share of var(d) 0.026; corr of yearly mean d with
  the year's loss anomaly -0.104. The gain is made inside decision years, not by base-rate tracking.
- Sponsor overdispersion against block-CV forecasts: 50 sponsors with >=4 resolved deals,
  chi-square 68.71 against about 50. Largest sponsor (id 13): 41 resolved deals, 19 losses, 12.5
  expected. Earlier prequential check (explore3) gave z=-0.13 on 132 deals. -> R7: sponsor random
  effect in the MAP fit, tested in block-CV (a sponsor's other years predict its held-out years).

## Sector effects: dead end (null_sector.txt). E000009 = base candidate B.

- Screening null: best of 20 random 8-level factors by in-sample chi-square, 150 draws: block-CV
  increment mean +0.001465, sd 0.001382, p95 +0.003626, max +0.007268. Real sector increment
  +0.003010 exceeds 134 of 150. Real chi-square 14.352 < median of screened random factors 14.834.
  => not adopted. (Cross-validating after screening overstates: exactly field note 3.)
- E000009 (cands/b_map_loyo_r1.py = V5 + ss_discount 0.5 + a_scale 0.9): dev -0.197109,
  paired gain +0.019968, t +2.385, 9/10 years positive, cal. slope 0.935, intercept -0.006.
- Replay 3 (replay3.txt): sponsor effect tau 0.3: walk-forward +0.02016 (base +0.01997);
  block-CV +0.01804 (base +0.01628); tau 0.5: +0.01914. Null for the sponsor family running
  (null_sponsor.py: K=1 pre-specified family, K=20 screened family).
- Posted M000004 (slope fact), M000005 (pipeline null), M000006 (sector dead end),
  M000007 (result E000009), M000008 (within-year fact).
Evaluator runs used: 6 of about 12 (E000004..E000009).

## Sponsor effect: implementation and null (in progress)

- Joint MAP with sponsor dummies (cand_base.py, sponsor_tau) is too slow on a selection-like
  timeline (timing_test.py: more than 120 s for 48 calls while other jobs ran; the base model
  takes 2.3 s). STOPPED the slow null job (null_sponsor.py, 40 of 80 draws done, no summary
  printed; partial output kept as null_sponsor_stopped_partial.txt).
- cand_eb.py: same model, sponsor effect as one empirical-Bayes step on the residuals of the cue
  model, u_s = sum(y-p) / (sum p(1-p) + 1/tau^2); O(m). With sponsor_tau 0 it reproduces
  E000009's replay exactly. replay4.txt (diagnostics): block-CV gain base +0.01628, tau 0.3
  +0.01778, tau 0.5 +0.01862, tau by moments +0.01818; walk-forward +0.01997 / +0.02018 /
  +0.02019 / +0.01969.
- Decision rule written BEFORE the null result: sponsor family is treated as pre-specified (N03
  implies a persistent sponsor trait; both planned sponsor checks were written before I saw any
  sponsor statistic), so adopt tau 0.3 (the first value tried) only if the real block-CV increment
  beats the 95th percentile of the K=1 permutation null; K=20 (screened) reported as sensitivity.
  Not adopting tau 0.5 or the moment estimate: picking the best of three on the same data is the
  screen again.

## Sponsor null (null_sponsor_eb.txt). Diagnostics, NOT scores.

- real block-CV increment of the EB sponsor effect (tau 0.3): +0.001501.
- K=1 null (one permuted sponsor factor, 100 draws): mean -0.000229, sd 0.000880, p95 +0.001359,
  max +0.002852; real exceeds 95 of 100 (permutation p = (1+5)/101 = 0.059).
- K=20 null (best of 20): mean +0.001063, p95 +0.002405; real exceeds 75 of 100.
- overdispersion statistic: real +18.708 exceeds 96 of 100 (K=1), 49 of 100 (K=20).
Borderline. With two families tested (sector, sponsor) a Sidak level is 0.0253: not met.
One more look with more power before deciding: does the continuous outcome (log multiple) show a
persistent sponsor component? (explore7.py)

## Close-out (round 1, stage ind)

Sponsor effect: NOT adopted. E000010 (dev, with sponsor effect) minus E000009: +0.000217 per deal,
t +0.709. Block-CV increment +0.001501; K=1 permutation p = 0.059, K=20: 75 of 100; log-multiple
between-sponsor F 1.108 (1473 of 2000). Two families tried -> Sidak 0.0253 not met.

FINALIST: cands/finalist.py (lean file; identical forecasts to cands/b_map_loyo_r1.py).
- dev E000011: -0.197109 (incumbent E000001: -0.217077); paired gain +0.019968, t +2.385, 9/10.
- selection E000012: coarse -0.1932977423 vs run_best_before -0.2132940604,
  beats_incumbent_by_one_paired_se true. One selection look used, the second left unused.
- Posted M000011 (result, the entry). Also M000009 (sponsor dead end), M000010 (fact).

Evaluator runs: 8 on dev (E000004..E000011), 1 on selection (E000012).
Background jobs: sector null, pipeline null, timing, fast sponsor null all finished;
the slow sponsor null (joint MAP, null_sponsor.py) was STOPPED at 40 of 80 draws, no summary.

What the field gave (FIELD_NOTES headings):
- "Damping by the reliability slope": carried over. b = 0.53 for all notes at face value (gain
  about 0), 0.75-0.78 for the data-updated model, formula b = V/(V+k*UNC/m) matched (0.78).
  Damping left the gain unchanged and raised t (1.339 -> 1.690 on the evaluator's series).
- "Paired yearly sums, centred departures": yearly sums/t used throughout; centring on a trailing
  window kept (cheap), but the year-shock term 2u*sum(d) is small here (sum d within +-1.9).
- "A no-skill null for the whole pipeline": carried over twice: pipeline null (300 of 300), and
  the screened-factor null that removed sector effects (+0.0030 apparent, +0.0015 from a screened
  random factor) and the sponsor effect.
- Cautions used: no recent window for r (Livezey), within-year gain check (Hamill-Juras),
  nothing learned in fit (Risbey).
What did NOT carry over as written: "fix the cue list from the large-sample notes; let outcomes set
one damping factor" (E000005: +0.008782) is beaten by letting outcomes update each note's
coefficient (+0.018330 undamped): the notes are wrong cue by cue (N04 sign, N08, N10, N11), which
one factor cannot repair.

What I could not check:
- whether the cue effects are stable beyond year 14 (N05's leverage effect differs between halves:
  -0.02 vs +0.87 in its sectors); selection gave one coarse number only.
- the selection-regime behaviour with 577+ outcomes on the evaluator: dev has 17-395 known
  outcomes; the 456-outcome regime was only replayed offline (leave three years out).
- whether N01 and N11 (large-sample notes that the table shows at under half their claim) are
  weaker here or just noisy; the prior weight 400 keeps them at about half-way.
- any dependence of the year's shared shock on decision-time information (15 yearly rates only).
Assumption leaned on most: decision years are exchangeable (stationary cue effects and base rate).

Next, if there were a next stage: per-class prior weights learned by the same leave-one-year-out
device; a second, separately damped component for extras (sector, sponsor) so each must earn its
own amplitude; a larger sponsor null once more years resolve.
Code: cands/finalist.py (finalist), cand_eb.py / cand_base.py (parametrised), replay.py (offline
protocol replay), null_pipeline.py, null_sector.py, null_sponsor_eb.py, slope_check.py, pairs.py.
