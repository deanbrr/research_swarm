# NOTEBOOK seat I.12 (independent arm, round 1, stage "ind")

## Orientation (from PROBLEM.md, CANDIDATE.md, RESEARCH_NOTES.md)
- Target: P(loss) per deal, score = negative Brier, mean over deals. Incumbent = running loss rate (-0.2133 dev).
- Dev = public years 5-14 (374 deals). fit() sees dev outcomes -> in-sample; a history-only learner is walk-forward everywhere.
- Selection = 12 later years; at its start history has 773 deals / 577 outcomes. So selection has MUCH more history than dev start (17 outcomes).
- Release test: paired, clustered by decision year, gain > 0.002 and ~1.8 SE.
- Host control: outcomes drawn at random with the incumbent's probability -> a candidate must not "gain" there.
- Notes: 12 claims, odds ratios. My prior reading of trustworthiness (to be checked on data):
  - large-sample, multivariate: N01 response_days (1.5/doubling vs 6d), N09 no-request (0.65), N03 prior quartile (2.2 bottom vs top), N07 entry premium (1.4 per 25%), N11 deal/fund hinge 10-20% (1.6 per 5pt)
  - weak sample / other population: N02 syndicate (64 deals), N12 gp_commitment (48 deals), N04 first-time (growth minority sample), N08 rollover (survey), N10 window (univariate, maybe confounded), N05 leverage (3 sectors only -> maybe sector-specific)
  - N06 add_ons is post-decision: unusable for the current deal.

## Plan
1. Explore public table: loss rate by year, univariate + multivariate logistic on years 0-14, check each note.
2. Candidate family: logistic model with priors from the notes (coefficients as prior means), updated walk-forward from history (MAP with Gaussian prior), intercept from running loss rate.
3. Experiments (dev, ~12): (a) notes-only fixed prior, trusted subset; (b) all notes; (c) prior + walk-forward MAP update; (d) prior strength; (e) extra features / sponsor effect; (f) shrink toward base rate.

## Exploration 1-2 (explore1.txt, explore2.txt) - 570 known outcomes, years 0-14, loss rate 0.314
- Yearly loss rate ranges 0.162..0.476 (n~40/yr) -> probably a vintage shock on top of binomial noise.
- Multivariate logit on note features (coef, se) vs note value:
  - lrd (log2 resp_days/6): 0.099 (0.135) vs 0.405 -> weaker than note; correlated with lsb (0.28), ldd (0.44)
  - rd_miss: -0.560 (0.223) vs -0.431 -> agrees (N09)
  - lsb (log2 breadth/2): 0.370 (0.114) vs 0.916 -> real, note (64 deals) exaggerated
  - spq (0..1): 0.544 (0.308) vs 0.788 -> agrees (N03)
  - first-time: +0.241 (0.221) vs -0.357 -> N04 wrong sign here (other population)
  - lev: 0.175 (0.099) vs 0.405; with interaction: lev outside sectors {1,4,6} 0.013 (0.125), extra inside 0.443 (0.208) -> N05 holds in its sample sectors only
  - prem: 0.291 (0.104) vs 0.336 -> agrees (N07)
  - roll: +0.031 (0.054) vs -0.223 -> N08 (survey) not in data
  - ldd: 0.015 (0.151) vs 0.336; univariate 0.232 (0.120) -> N10 confounded (by lsb/lrd)
  - dfr hinge: 0.005 (0.261) vs 0.470 -> no evidence, but few deals above 10% (117)
  - lgp (log2 gp/2.07): -0.420 (0.114) vs -0.799 -> real, note (48 deals) exaggerated
- Decision: history-only learner (walk-forward on every split; selection start already has 577 outcomes in history, so fit() adds nothing).
  MAP logistic with Gaussian priors centred on (discounted) notes.

## Exploration 3 (explore3.txt)
- Core logit (lrd, rd_miss, lsb, spq, first, lev_cyc, lev_non, prem, lgp): ll -321.81. lev_cyc 0.452 (0.167), lev_non 0.019 (0.124).
- Adding any other field: nothing clears z=2 except sector3 (-0.92, z=-2.77) and sector0 (+0.60, z=2.0); sector block LR 13.6 on 7 df, p=0.059. ldd, dfr hinge, roll, growth, margin, conc, tenure, age, employees, data room, deck, visits, board, fee, auction, advisor, region, year: all |z|<1.9.
- Early (yrs 0-7) vs late (8-14): lsb 0.50 vs 0.21, rd_miss -0.87 vs -0.10, lev_cyc 0.10 vs 0.90; rest stable. Within noise (each se 0.15-0.3), no clear drift.
- Year residuals: sum z^2 = 24.6 on 15 (p=0.038) -> vintage shock sd ~0.3 logit; lag-1 autocorr -0.47 (not exploitable; outcomes arrive 5y late).
- Sponsor residuals: sum z^2 108.8 on 96 (p=0.16); split-half corr 0.18 (50 sponsors) -> weak.
- log(multiple): OLS on core has higher t for spq (-4.0), lrd (-2.2), prem (-3.8), lsb (-3.8), lgp (4.0), rd_miss (2.8); resid sd 0.655.
  loss == (multiple<1) exactly. Implied logit coef (-2.52*b): lrd 0.20, rd_miss -0.43, lsb 0.29, spq 0.87, first 0.14, lev_cyc 0.23, lev_non 0.035, prem 0.28, lgp -0.32
  -> matches N09 (-0.431), N03 (0.788), N07 (0.336) closely; N01 and N05 about half the note; N02 and N12 about a third/0.4 of the note.
- add_ons in logit -0.646 (0.086) (note -0.598) but post-decision.

## Exploration 4 (explore4.txt) - OLS on log(multiple), core + one extra
- ldd t=-0.75, dfr hinge t=-0.47 (implied logit 0.09 vs note 0.47), roll t=-0.95 (wrong sign): N10, N11, N08 not visible in public data.
- Sector block F=2.99, p=0.0044: sector5 staples +0.259 (t 3.0), sector3 business services +0.187 (t 2.3), sector0 software -0.189 (t -2.1), sector1 industrials -0.170 (t -1.9). -> sector effects look real; include with shrinkage.
- Year means of residual: variance 0.0213 vs 0.0113 expected from noise -> vintage shock sd ~0.10 in log multiple; autocorrelations are noise.
- Sponsor: between MS 0.480 vs resid var 0.422; split-half corr 0.06; past sponsor residual/add-on mean do not predict (0.035/0.042). -> no sponsor effect; drop.
- Within-winner / within-loser OLS slopes are consistent with a location-shift model truncated at 0 (expected 0.48x / 0.27x of overall slope).
- Working hypothesis: log multiple = a + x.b + vintage shock + noise (sd ~0.65), loss = multiple<1. Then regression on log multiple is the efficient estimator, and logit coef ~ -2.5*b.
- Two candidate families: L = MAP logit on loss with note priors; R = Bayesian linear regression on log multiple with note priors mapped to that scale, P(loss)=F(-mu/sigma_pred).

## Exploration 5 (explore5.txt)
- OLS residuals of log multiple: skew 0.25, excess kurtosis 1.55 -> not normal; normal-cdf loss prob over-predicts low risk quintiles (0.138 vs 0.114 actual); empirical-cdf version calibrated.
- Separate logits at cuts of the multiple (0.6..3.0): lsb, prem, rd_miss stable across cuts; spq 0.49/0.46/0.54 at cuts 0.6/0.8/1.0 but 0.98/1.37/1.56 at 1.25/1.6/2.2 (sponsor quality moves the upside more than the loss odds); lev_cyc and lgp fade at high cuts.
  -> pure location-shift regression on log multiple is misspecified for spq. Family R only as an experiment; if used, cuts near 1 only (0.8, 1.0, 1.25).

## Design decisions (before first eval)
- Family L: MAP logistic on loss from history (walk-forward), Gaussian priors:
  lrd 0.40 (sd .2), rd_miss -0.43 (.2), lsb 0.46 = half of N02 (.25), spq 0.79 (.25), first 0 (.25), lev_cyc 0.405 (.2), lev_non 0.2 (.2), prem 0.336 (.15), lgp -0.40 = half of N12 (.25), dfr hinge 0.35 (.25), sector effects 0 (.25). Drop N08 roll, N10 ldd, N06 add_ons.
- Features centred on the mean over all deals seen so far (decision-time fields only); intercept prior logit(0.30) (PROBLEM.md: constant at loss rate scores about -0.21).
- Predictive shrink for parameter uncertainty: p = sigmoid(eta / sqrt(1 + pi*v/8)).
- Experiments planned: E1 incumbent-like control is already in ledger; E1 notes fixed (no learning); E2 L learn; E3 all notes at face value; E4 no sectors; E5 multi-cut (0.8/1/1.25); E6 prior sd; E7 blend.

## Dev evaluations
- Incumbent on dev (series E000001/E000002, run by host before me): -0.21708 (the -0.21329 in `state` is its selection-split bucket).
- E000004 cand_L1.py (MAP logit, note priors, walk-forward learning, sectors): -0.19179 (se 0.00926), AUC 0.704, calibration slope 0.908. Paired vs incumbent +0.02528, year-cluster se 0.01370 (t 1.85); by year: 6 +0.100, 8 +0.056, 11 +0.046, 12 -0.059.
- E000005 cand_L0.py (same but slopes frozen at prior, no sectors; only intercept learned): -0.19275, calibration slope 0.803.
  -> the prior alone carries almost all of the dev gain; learning adds +0.001 in the small-history regime (17..390 outcomes). Fixed prior is over-confident (slope 0.80).
- Note: in-sample core logit fit on all 570 improves Brier by 0.023 over a constant; L1 walk-forward is +0.021 over the dev constant-rate reference (0.21294) -> near the ceiling of this feature family. Remaining upside must come from new signal, not better weights.

## Exploration 6-7 (explore6.txt, explore7.txt): screen of 79 extra terms (bins of every raw field, pairwise interactions, squares, sector-specific slopes)
- Nothing convincing. Smallest p: sector-specific spq slopes, logit LR 23.9 on 7 df (p 0.0012) but OLS p 0.10; with 158 tests Bonferroni ~0.19. Healthcare (sector 2) has a steep quartile gradient (0.06/0.20/0.49/0.73), others flat/noisy. No note hints at it -> not used.
- All 14 "other" raw fields in quintile bins: p > 0.12 in both models. Deal counts per year are under-dispersed vs Poisson (var 23 vs mean 39): no hot-market signal.
- Estimation-noise budget at selection start (577 outcomes), from posterior sds: excess Brier ~0.004-0.005 of a ~0.02-0.025 gain; ordinal 3-cut information (+26% Fisher information by my calculation) would save ~0.0006 at the cost of a misspecified spq slope -> multi-cut idea dropped without spending an eval.

## Remaining plan (ablations, one change each, all vs E000004)
E3 no sector effects; E4 no dfr hinge (N11 off); E5 pooled leverage slope (N05 at face value for all sectors); E6 prior sd x2; E7 prior sd x0.5;
E8 red-team control: every usable note at face value (incl. N04 sign, N10, N08, full N02/N12) with the same learning -> does the gain depend on my data-informed discounts?

## Ablations on dev (paired vs E000004 = L1 -0.19179; year-cluster se in brackets)
- E000006 no sector effects: -0.19294, diff -0.00114 (0.00073)
- E000007 no dfr hinge (N11 off): -0.19127, diff +0.00052 (0.00050)  -> N11 does not help on dev
- E000008 pooled leverage slope: -0.19452, diff -0.00272 (0.00128)   -> N05 only in its sample sectors
- E000009 prior sd x2: -0.19488, diff -0.00309 (0.00186)             -> looser prior hurts with 17..390 outcomes
- E000010 red-team control, all notes at face value + same learning, no sectors: -0.19930, diff -0.00751 (0.00326); still +0.0178 over incumbent (-0.21708); calibration slope 0.67
- E000005 slopes frozen at prior: diff -0.00096 (0.00158)
- All of these choices were informed by the same public outcomes, so dev differences are optimistic for the discounts; the face-value control shows ~70% of the gain does not depend on them.
- posted M000001 (fact notes vs data), M000002 (result L1), M000003 (result L0), M000004 (dead_end pooled leverage); m05-m08 see below
- posted M000005 (dead_end face-value control), M000006 (dead_end sd x2), M000007 (fact N11 hinge), M000008 (fact sectors).

## Thinking after 7 dev evals
- Dev walk-forward has 17..390 known outcomes; selection has 577..~1040. Dev cannot tell me how prior vs data should be weighted when data are plentiful.
- Device: a diagnostic candidate that uses fit(train) and, for the deals of decision year y, trains on all public outcomes of the OTHER years (leave-one-year-out). The evaluator scores it, so the number is an evaluator score, but it is a cross-validated score at ~530 training outcomes, NOT walk-forward. Diagnostic only, never a finalist; label it as such when posting.
- Use it for: prior sd x1 / x2 / x0.5 at ~530 outcomes; maybe sectors and N11 on/off.
- Multi-cut / latent regression dropped: separate logits by cut show spq acting above the loss threshold (0.54 at cut 1.0 vs 1.37 at 1.6), lev and lgp fading above it; a two-part process (loss, then size) would make the logit on loss sufficient.

## Leave-one-year-out diagnostics through the evaluator (fit() table, train on other years; NOT walk-forward; ~530 training outcomes per fold)
- E000011 cv_sd1 (L1 priors): -0.18949, calibration slope 0.983
- E000012 cv_sd2 (prior sd x2): -0.19130, paired vs E000011 -0.00181 (cluster se 0.00120)
- E000013 cv_sd05 (prior sd x0.5): -0.18875, paired +0.00074 (0.00116)
- E000014 cv_nodfr (N11 hinge off): -0.18911, paired +0.00038 (0.00037)
- E000015 cv_nosec (no sector effects): -0.19113, paired -0.00164 (0.00142)
- Reading: even with ~530 outcomes the note priors should stay at least as tight as in L1; looser is worse. Sector effects earn more with more data (+0.0016 vs +0.0011 walk-forward). The N11 hinge earns nothing in either design.
- Circularity caveat: prior means were chosen after seeing these outcomes, so tight-prior results are optimistic.

## Finalist decision
- cand_nodfr.py (= L1 without the N11 hinge; walk-forward dev E000007 -0.19127). Prior scale left at 1.0 (0.5 vs 1.0 not separable: +0.00074 +- 0.00116). 12 dev evals used (E000004..E000015).
- E000016 finalist.py on dev (walk-forward): -0.19127 (twin of E000007, correlation 1.0; adds winsorised features and output clip [0.02, 0.98], neither binds on the public table).
- E000017 finalist.py on SELECTION: bucketed score -0.1932977423 (incumbent bucket -0.2132940604, step 0.00667), beats_incumbent_by_one_paired_se = true, health ok, 480 deals. One selection look used, one left unused.
- posted M000009 (fact prior width, leave-one-year-out), M000010 (fact N11 leave-one-year-out), M000011 (fact sectors leave-one-year-out), M000012 (RESULT finalist on selection, E000017).

## Closing entry (round 1, stage ind)
- Tried: 13 dev evaluations (E000004..E000016): note-prior logistic model walk-forward (L1), frozen prior, five one-change ablations (sectors, N11 hinge, pooled leverage, prior sd x2, all notes at face value), five leave-one-year-out diagnostics (prior sd x1/x2/x0.5, N11 off, sectors off), finalist. One selection look (E000017).
- Learned: the notes carry most of the gain once sorted by sample quality; learning from history adds little with <400 outcomes and more with ~530; looser priors hurt in both regimes; leverage matters only in the N05 sample sectors; N11, N08, N10, N04 have no support in the public table; sector effects are worth ~0.001-0.002.
- Not tried / next: (1) log(multiple) as extra information (cuts near 1 only, because spq acts above the loss threshold); (2) sector-specific quartile slope (healthcare gradient, logit LR p 0.0012 before multiplicity); (3) prior sd x0.7 and N01 at 0.3; (4) missing-value indicators of growth/margin/rollover with tight priors.
- Could not check: whether the discounts hold on fresh data beyond one coarse selection look; drift after year 19; whether vintage shocks are forecastable (15 public vintages, no usable autocorrelation); the host's random-outcome control.
- Assumption leaned on most: the process behind years 0-14 (which notes hold, and at what size) continues unchanged in later decision years.
- Code: finalist.py (finalist), template.py + make_variants.py (walk-forward variants), make_cv.py (leave-one-year-out diagnostics), pairdiff.py (paired differences from evaluator series), replay.py / stress2.py (prediction replay and edge cases; no scores), explore1-7.py with .txt outputs.
- No background jobs were started.
