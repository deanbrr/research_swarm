# NOTEBOOK seat I.6 (independent arm, round 1, stage "ind")

## Orientation (from PROBLEM.md, CANDIDATE.md, RESEARCH_NOTES.md)

- Target: P(loss) per deal, score = negative Brier, mean over deals. Constant = loss rate scores about -0.21.
- Incumbent: running loss rate of known outcomes (cand f4a76fe15768), dev public score -0.2132940604.
- Dev split = public deals of years 5-14 (374 deals). In-sample if a model is fitted in `fit`;
  walk-forward if it learns from `history` only. Selection = 12 later years; there `fit` and `history`
  both see 773 deals / 577 outcomes at the first quarter.
- At first dev quarter only 17 outcomes are known -> priors matter on dev, less on selection.
- Year clusters: deals of one decision year share five years -> common vintage shock; gate test uses yearly clusters.
- Selection feedback: bucketed, step 0.00667, 2 looks per stage.
- Notes (12 claims, odds ratio for loss):
  - N01 response_days: x1.5 per doubling vs 6 days (n=2300, multivariate) - credible
  - N02 syndicate_breadth: x2.5 per doubling vs 2 (n=64, one investor's log) - weak sample
  - N03 sponsor_prior_quartile: x2.2 bottom vs top, equal steps (n=3100) - credible
  - N04 first-time sponsor (quartile NaN): x0.7 (n=410 minority growth - other segment) - doubtful
  - N05 leverage: x1.5 per turn (n=880, industrials/consumer discretionary/energy+materials only) - maybe sector-specific
  - N06 add_ons: x0.55 per add-on - NOT available at decision time (post-decision field)
  - N07 entry_multiple / sector_median_multiple: x1.4 per +25% premium (n=2700, multivariate) - credible
  - N08 management_rollover: x0.8 per 10 points (n=520, survey of practitioners) - doubtful
  - N09 response_days missing: x0.65 vs answered in 6 days (n=2300) - credible
  - N10 days_to_decide: x1.4 per halving (n=1150, univariate, nothing held fixed) - maybe confounded
  - N11 deal_to_fund_ratio: flat to 10%, x1.6 per +5 points up to 20% (n=2900, multivariate) - credible
  - N12 gp_commitment: x0.45 per doubling (n=48) - weak sample

## Plan (written before computing)

1. Offline data look (own script, public table only): loss rate by year; univariate + multivariate
   logistic checks of each note against the 570 known outcomes; missingness patterns; sponsor effects;
   year (vintage) effects and whether `sector_median_multiple` level predicts them.
2. Candidate family A: note-prior logistic model (coefficients from credible notes, intercept re-fitted on
   history) - no fitting of slopes. Tests: do the notes transfer at all?
3. Candidate family B: Bayesian (MAP) logistic regression fitted on `history` each quarter with priors
   centred on the notes (tight for credible notes, wide/zero-centred for doubtful ones). Walk-forward on dev.
4. Extras one at a time: sponsor random effect, vintage/market-level term, shrink-to-base-rate blend.
   Each must improve walk-forward dev score to stay.
- What would change my mind: if family A already matches B, slopes should stay at the notes (less variance);
  if a doubtful note is contradicted by the public table with a clear sign, drop or reverse its prior.

## Data look 1 (explore1.py -> explore1.txt)

- 773 deals, 570 known outcomes, loss rate 0.314. 106 sponsors (median 5 deals, max 64). Quartile and gp_commitment change within sponsor over time.
- Year loss rates range 0.162 to 0.476 (n about 28-45 a year) -> vintage shocks look real.
- Univariate (known outcomes):
  - quartile 1/2/3/4/NaN: 0.194 / 0.294 / 0.365 / 0.317 / 0.375 -> N03 direction ok; N04 (first-time = safer) NOT seen: NaN is the highest.
  - gp_commitment quintiles 0.404 -> 0.191 (N12 direction ok).
  - response_days quintiles 0.299 -> 0.397/0.420; missing 0.227 vs present 0.356 (N01, N09 ok).
  - days_to_decide quintiles 0.339 .. 0.250 (weak, N10 direction).
  - syndicate_breadth quintiles 0.235, 0.239, 0.286, 0.277, 0.469 (N02 direction; size to check).
  - deal_to_fund quintiles flat 0.342 .. 0.316 (N11 not visible in quintiles; needs the >10% hinge).
  - leverage quintiles 0.255 -> 0.372 (N05 direction).
  - premium quintiles 0.228 -> 0.412 (N07 ok). entry_multiple top quintile 0.453.
  - rollover: no monotone pattern (N08 not visible).
  - sector 3 (business services) 0.176, sector 0 (software) 0.433.
- Rule 1 reading: I do not compute Brier scores of candidates offline. Offline work = coefficient tables,
  standard errors, stability; every candidate score comes from `SW eval`.

## Data look 2 (explore2.py -> explore2.txt): notes vs public table, logistic coefficients (n=570)

Joint fit of the note features, coefficient (se) vs note value:
- resp_log2 +0.099 (0.135) vs N01 +0.405  -> data 2.3 se below the note
- no_request -0.560 (0.223) vs N09 -0.431 -> consistent
- synd_log2 +0.370 (0.114) vs N02 +0.916  -> real (z 3.3) but note far too large (4.8 se)
- quart_01 +0.544 (0.308) vs N03 +0.788   -> consistent
- first_time +0.514 (0.277) vs N04 -0.357 -> sign opposite (coding: relative to top quartile)
- lev +0.175 (0.099) vs N05 +0.405; split: cyclical sectors (1,4,6) +0.456 (0.168), other sectors +0.013 (0.125)
  -> the note holds in the sectors its sample came from, not elsewhere
- prem +0.291 (0.104) vs N07 +0.336       -> consistent
- roll10 +0.031 (0.054) vs N08 -0.223     -> not there (4.7 se)
- dtd_halv +0.015 (0.151) vs N10 +0.336   -> gone once resp/synd are in (corr dtd~resp 0.45, dtd~synd 0.34)
- dtf_hinge +0.005 (0.261) vs N11 +0.470  -> not visible, 1.8 se below note (only 117 known deals above 10%)
- gp_log2 -0.420 (0.114) vs N12 -0.799    -> real (z -3.7) but note too large (3.3 se)
- sector 3 (business services) -1.21 (0.41) in the all-feature fit; no other no-note feature above |z| 1.6.
- add_ons: loss rate 0.589 at 0 add-ons down to 0.0 at 6+, but it is recorded after the decision (N06 unusable for current deals).
- Stability years 0-7 vs 8-14: lev -0.05 vs +0.43; no_request -0.85 vs -0.18; the others similar.

Next: (a) the continuous outcome `multiple` (in history) may carry more information than the binary loss;
(b) year shocks: size, persistence, link to market multiple level; (c) sponsor effect beyond covariates.

## Data look 3 and 4 (explore3.txt, explore4.txt)

- log(multiple): mean 0.305, sd 0.705, skew 0.18, excess kurtosis 1.34 (heavier tails than normal). Loss = log multiple < 0.
- Year shocks: one-way anova on log multiple F=2.37, p=0.0034; within-year sd 0.694, between-year sd 0.132.
  Lag-1 autocorrelation of year means -0.45 (15 years; no positive persistence). Year mean of sector median
  multiple does not track the year loss rate (corr -0.20, n=15).
- `multiple` carries information beyond `loss`: within non-losses corr(log multiple, logistic score) = -0.224
  (n=391), within losses -0.123 (n=179). OLS on log multiple gives larger |z| than the logistic fit for
  quart_01 (4.10 vs 1.83), prem (3.76 vs 2.76), first_time (2.95 vs 2.00), resp (1.70 vs 0.69); smaller for
  lev_cyc (2.17 vs 2.72) and sector3 (2.24 vs 2.77) -> those two may act on the spread, not the mean.
- Sponsor effect beyond covariates: overdispersion ratio 1.441 (simulated null mean 0.995, sd 0.199, p=0.022).
  But prior-residual -> later-residual correlation is weak: -0.049 (n=211), +0.081 with >=3 prior outcomes (n=132).
- Design consequence: candidate should learn from the continuous outcome in `history` (walk-forward, so the
  dev score is honest), and map location/spread to P(log multiple < 0).

## Data look 5 (explore5.txt): location / spread / variance components of log multiple

- OLS log multiple ~ all features + year dummies (n=570), |z|>2: no_request +0.149 (z 2.39), synd_log2 -0.120
  (z -3.78), quart_01 -0.343 (z -3.81), first_time -0.220 (z -2.64), prem -0.120 (z -4.16), gp_log2 +0.118
  (z 3.59), conc_log -0.144 (z -2.34), sector5 +0.368 (z 3.02, vs software). Residual sd 0.638, excess kurtosis 1.42.
- Not there in the mean: resp_log2 -0.043 (z -1.05), roll10 -0.013, dtd_halv -0.038, dtf_hinge -0.041, lev -0.001,
  lev_cyc -0.076 (z -1.31).
- Spread model (log res^2 on features): 2 of 40 features above |z| 2 (site z 2.44, emp_log z 2.45) -> chance
  level; treat the spread as constant.
- Sponsor variance component on residuals: F=1.12, p=0.2254, between-sponsor sd 0.086 vs within 0.601; prior
  sponsor residual does not predict the next one (corr -0.044 n=211; +0.087 n=86 with >=5 earlier outcomes)
  -> no sponsor random effect in the candidate.
- Logit-to-log-multiple scale: OLS coefficient is about -0.3 to -0.4 times the logistic coefficient.

Decisions so far:
- Family C (continuous): ridge regression of log multiple on note features with note-centred priors, then
  P(loss) = empirical CDF of residuals at -mu. Family L (binary logistic MAP, same priors) as the comparison.
- Priors come from the notes (discounted by their own sample descriptions), not from the public-table
  estimates: the table reaches the model through `history`, so a table-derived prior would count it twice.

## Data look 6 (explore6.txt): functional form on log multiple (year dummies + 10 features)

- With quartile centred (first_time relative to the average established sponsor): first_time -0.064 (z -0.96):
  N04 (first-time safer) is not there; quart_c -0.343 (z -3.90); resp_log2 -0.062 (z -1.69); lev_cyc -0.074
  (z -1.66); lev_non -0.025 (z -0.69); dtf_hinge -0.060 (z -0.79).
- Sector dummies: F=2.83, p=0.0067 (sectors 3 and 5 better than software by +0.324 and +0.386) -> shrunk sector effects.
- No curvature (squares of synd, gp, prem, resp, leverage: p 0.26 to 0.89), no interactions tested (p > 0.28),
  no time trend in synd/gp/prem slopes (p=0.76). Quartile steps equal (p=0.55). Region p=0.83.
- No-note extras: fee terms p=0.089, customer concentration p=0.12, board p=0.22, rollover p=0.37, dtd p=0.47.
- Residuals: t fit df=4.42; logistic fit scale 0.338. Quantile at p=0.3 is -0.42 sd (normal -0.52): peaked centre.
- Logistic errors make the model exactly logit: log M = mu + s*eps, eps logistic -> P(loss) = sigmoid(-mu/s).
  With s=0.338 the OLS coefficients convert to note units: no_request -0.44 (note -0.431), prem +0.343
  (note +0.336) -> the two best-determined credible notes reproduce almost exactly.

Decision: Family C = maximum a posteriori fit of  z_i = g*y_i + a + x_i'b  with logistic density
(g = 1/s, concave log-likelihood), priors on b in note (log-odds) units; P(loss) = sigmoid(a + x'b).

## Data look 7 (explore7.txt): logistic-error location model on log multiple, coefficients in log-odds units

- Flat priors (sectors sd 0.4), n=570: scale s=0.3426. Standard errors are about 27% smaller than the binary
  logistic fit on the same rows (synd 0.084 vs 0.115, prem 0.077 vs 0.105, quart_c 0.233 vs 0.315).
- Its index is calibrated against the binary outcome: logistic regression of loss on the index gives
  intercept -0.043 (se 0.128), slope 0.983 (se 0.129); mean predicted 0.3201 vs observed 0.3140.
- Coefficient (se) vs note: resp +0.190 (0.105) vs 0.405; no_request -0.502 (0.165) vs -0.431; synd +0.347
  (0.084) vs 0.916; quart_c +0.957 (0.233) vs 0.788; first_time +0.167 (0.174) vs -0.357; lev_cyc +0.298
  (0.117) vs 0.405; lev_non +0.047 (0.096) vs 0.405; prem +0.311 (0.077) vs 0.336; dtf_hinge +0.091 (0.192)
  vs 0.470; gp -0.320 (0.085) vs -0.799; roll10 +0.037 (0.043) vs -0.223; dtd +0.084 (0.111) vs 0.336.
- Halves: lev_cyc +0.03 (0.18) in years 0-7 vs +0.55 (0.17) in years 8-14; the rest within about 1.5 se.

## Candidate design v1 (c1.py), fixed before the first eval

Features (log-odds prior mean, sd), all learned from `history` only (no `fit`):
resp_log2 (+0.405, 0.15) N01 | no_request (-0.431, 0.15) N09 | quart_c (+0.788, 0.25) N03 | prem (+0.336, 0.12) N07
dtf_hinge (+0.470, 0.20) N11 | lev_cyc (+0.405, 0.15) N05 in its own sectors | lev_non (+0.20, 0.25) N05 outside its sample
synd_log2 (+0.45, 0.35) N02 halved, 64 deals | gp_log2 (-0.40, 0.35) N12 halved, 48 deals
first_time (0, 0.30) N04 other asset class | roll10 (0, 0.10) N08 survey | dtd_halv (0, 0.20) N10 univariate
8 sector effects (0, 0.35). Intercept at the mean deal: (logit 0.30, 0.5). N06 (add_ons) unused: not known at decision time.
Prediction = sigmoid(index / sqrt(1 + 0.346 * posterior variance of the index)), clipped to [0.02, 0.95].

Planned dev experiments (one change each): E1 C1 base | E2 binary-likelihood twin | E3 slopes fixed at priors
| E4 notes ignored (zero-mean priors) | E5 no sector effects | E6 extra no-note block | E7 year random effect
| E8/E9 prior width x0.5 / x2 | then decide.

## Experiments (dev split, walk-forward; ids from the evaluator)

- E000004  c1.py (design v1, continuous likelihood): -0.18971 (se 0.00783), auc 0.7091, calibration intercept
  -0.172 slope 0.918, mean probability 0.3306 vs loss rate 0.3075. Incumbent on dev (E000001 series): -0.217077.
  Paired c1 - incumbent: +0.027362, se by year cluster 0.017366 (t +1.58), 7 of 10 years ahead; year 6 +0.1354,
  year 12 -0.0629 (loss rate 0.179 that year; model mean prediction 0.409).
- E000005  c2_binary.py (same priors, binary likelihood on loss only): -0.19125 (se 0.00884).
  Paired c1 - c2: +0.001531, se by year cluster 0.003453 (t +0.44), 5 of 10 years -> not separated on dev.
- Level check (calib_c1_c2.txt): mean prediction by year; c1 above c2 by 0.02-0.045 in years 6-10 (few known
  outcomes), within 0.016 from year 11 on. explore8.txt: yearly means of the signals move about as much as
  sampling alone gives (resp_log2 0.195 vs 0.131 expected, quart_c slope t +2.98, roll10 slope t +2.62 are the
  exceptions) -> no drift correction.
- Lesson on power: paired se between sibling variants is about 0.002-0.0035, so dev can only catch mistakes,
  not rank refinements. Refinements are decided on principle + the coefficient tables; dev is the sanity check.
- E000006  c3_facevalue.py (all notes at face value, slopes not learned, no sectors): -0.209534 (se 0.012864),
  calibration slope 0.486 -> dead end (posted M000004).
- E000007  c4_nonotes.py (zero-centred priors, same learning): -0.199054; notes worth 0.0093 on dev (M000005).
- explore9.txt: Laplace log-evidence on the 570 known outcomes, relative to the c1 defaults:
  sector_sd 0.0 -1.68 / 0.2 +0.08 / 0.5 -0.95; extra block sd 0.03 -0.33 / 0.05 -0.94 / 0.12 -4.73 (no support
  for the no-note block); year_sd 0.25 +2.42 / 0.4 +2.22; prior_scale 0.5 +2.58 / 2.0 -5.29; notes off -10.03.
  Caveat: the prior means were set after looking at this table, so the prior_scale result flatters tight priors.
- E000008  c5_year.py (c1 + year random effect sd 0.3): -0.188698 (se 0.007406), calibration slope 0.973.
  Paired vs c1: +0.001017, se by year cluster 0.000954 (t +1.07). Kept: anova, evidence and dev agree.
- Posted so far: M000001 (fact, notes vs table), M000002 (c1), M000003 (binary twin), M000004 (face value dead end),
  M000005 (no notes).
- explore10.txt: add_ons correlates 0.511 with the deal's own log multiple, has no sponsor component (F=1.12,
  p=0.2292; net of own multiple F=0.96), and a sponsor's earlier add-on record does not predict the next deal
  (corr with loss -0.042, n=211). N06 has no decision-time route.
- E000009  c6_naive.py (c5 with face-value prior means and sd = 3/sqrt(note sample), learning on): -0.191181,
  calibration slope 0.826. Paired vs c5: -0.002484, se by year cluster 0.002648 (t -0.94), ahead in 2 of 10 years.
  -> reading the caveats is worth about 0.0025 on dev; learning rescues most of the face-value trap
  (-0.209534 without learning). The approach does not hinge on my discounts.
- E000010  c7_nosector.py (c5 without sector effects): -0.190914. Paired vs c5: -0.002216, cluster se 0.001171
  (t -1.89), ahead in 3 of 10 years -> sector effects stay.
- E000011  c8_plugin.py (c5 without integrating posterior variance): -0.188749; paired vs c5 -0.000051
  (t -0.16); calibration slope 0.915 against 0.973 -> integration kept (no Brier cost, better slope).
- explore11.txt: no year-level predictor of the vintage shock (deal count r=+0.393 p=0.148; market level
  r=-0.196 p=0.484; 15 years). Years 17-19 have market levels below any year with a known outcome.

Decision for the finalist: c5 configuration (continuous likelihood, note priors v1, sectors sd 0.35, year effect
sd 0.3, integration on) + two safety changes that do not alter dev behaviour: rows with a known loss but no
usable multiple enter through the binary likelihood; any numerical failure falls back to the running loss rate.

## Finalist and close (round 1, stage ind)

- E000012  final.py on dev: -0.188698 (se 0.007406); per-deal scores identical to c5_year.py (E000008).
  check_final.txt: max |final - c5_year| over the public walk-forward 0.000e+00; survives missing multiples,
  damaged current fields, no known outcomes, empty history. check_size.txt: 48 calls at selection sizes
  (1,042 known outcomes at the last call) in 1.76 s.
- E000013  final.py on SELECTION (the one look used; 1 of 2 left, not to be used for tuning):
  coarse score -0.1932977423 (step 0.006665), 480 deals, health ok, beats_incumbent_by_one_paired_se = true;
  incumbent's selection score -0.2132940604. Posted as M000008 (the entry in the comparison).
- E000001/E000002 are the incumbent on dev (unit scores equal the running-loss-rate rule exactly): -0.217077.
- Dev evals used: 9 (E000004 to E000012). Selection looks used: 1.
- Messages: M000001 fact notes vs table | M000002 c1 | M000003 binary twin | M000004 dead end face value
  | M000005 no notes | M000006 year effect | M000007 fact no-note block | M000008 FINALIST | M000009 red-team
  naive priors | M000010 dead end no sectors | M000011 plug-in | M000012 dead end add_ons / sponsor
  | M000013 fact vintage not predictable.

### Red-team of the finalist (own test; the brief named none)
1. Level effect? No: dev Brier 0.188698 against 0.212939 for the constant at the realised loss rate of the same deals.
2. Hindsight in the priors? Bounded: face-value priors with sd 3/sqrt(n) and learning still score -0.191181
   (E000009); no notes at all -0.199054 (E000007); incumbent -0.217077.
3. Not run by me: the host's random-outcome control on the selection split.

### What I could not check
- Continuous vs binary likelihood out of sample: dev did not separate them (+0.001531, t +0.44).
- Whether N01 (response days) and N11 (fund share) are at note size or at the table's lower estimates
  (about 2 se apart); the finalist's posterior sits in between (0.248 and 0.298 at the end of year 19).
- Stability of slopes after year 19 (leverage in cyclical sectors +0.03 in years 0-7, +0.55 in years 8-14).
- The size of the selection gain beyond its bucket and the one-se bit; whether it clears the gate's
  1.8 cluster-se test on a fresh slice (dev: t +1.62 with 10 year clusters).
- How the control data set fills `multiple`; the finalist uses the binary likelihood for rows without one.
- How much the dev scores of prior-dependent variants are flattered by priors set after seeing the table
  (the dev outcomes are in it); the naive control puts it near 0.0025.
- Assumption leaned on most: the location-shift link between the decision-time signals and the five-year
  multiple (logistic errors, stable slopes) keeps holding after year 19.

### What I would do next
- A second, independent look at N01/N11 as outcomes of years 15-19 arrive (the model does this by itself).
- Tighter zero-centred priors for first_time / roll10 / dtd_halv (evidence +0.25 to +0.40 each; gain below
  what dev can show).
- Code: final.py (finalist), c1.py + mk.py (variants), explore1-11.py (table analysis), cmp.py (paired
  comparison from evaluator series), smoke.py / check_final.py / check_size.py (mechanics).
