# NOTEBOOK seat I.10 (independent arm, round 1, stage "ind")

Field: health-record informatics, informative missingness.

## What I took from the inputs (written before any computing)

Problem
- Target: P(loss) per deal; score = negative Brier, mean over deals. Incumbent = running loss rate. Dev = years 5-14 (374 deals).
- `fit(train)` sees outcomes of years 0-14, so a fit-trained model is in-sample on dev. `history`-only learning is walk-forward everywhere.
- Selection = 12 later years; at its first quarter 577 outcomes known. Dev starts with only 17 known outcomes.
- Release test: paired, clustered by decision year, gain > 0.002. Control data set with random outcomes refutes skill that is not there.
- add_ons / multiple are post-decision: in history only, never in current.

RESEARCH_NOTES (12 claims, odds ratios for loss)
- N01 response_days: 1.5 per doubling vs 6 days (n=2300, adjusted)
- N02 syndicate_breadth: 2.5 per doubling vs 2 (n=64, one investor) -- weak
- N03 sponsor_prior_quartile: 2.2 bottom vs top, equal steps (n=3100)
- N04 first-time sponsor (quartile NaN): 0.7 (n=410, minority growth = other population)
- N05 leverage: 1.5 per turn (n=880, three sectors only: industrials, consumer discretionary, energy+materials)
- N06 add_ons: 0.55 each -- post-decision, not usable for current deals
- N07 entry_multiple/sector_median: 1.4 per +25% premium (n=2700, adjusted)
- N08 management_rollover: 0.8 per 10 points (n=520, survey)
- N09 no request (response_days NaN): 0.65 vs answered in 6 days (n=2300)
- N10 days_to_decide: 1.4 per halving (n=1150, unadjusted)
- N11 deal_to_fund_ratio: 1.6 per 5 points between 10% and 20% (n=2900, adjusted)
- N12 gp_commitment: 0.45 per doubling (n=48) -- weak

FIELD_NOTES (three methods)
- "Absence coding: flag with fixed fill, pooled to a count": flags for no-request and first-fund, fixed fills, one count of unreported items (per deal and as sponsor running share). Carry-over check: flag coefficients years 0-7 vs 8-14; deals per absence pattern.
- "Process cues as their own block, tested against reported values": nested models base / +values / +process / +both, walk-forward on years 5-14, Brier differences summed by year, repeat with loss shuffled within year. Sponsor usual level + deal departure.
- "Outcome-free check that the recording process has not drifted": absence rates by year; membership model resolved vs unresolved with whole-year shuffles; in predict, shrink a flag when its recent rate departs from the rate among resolved deals.
- Cautions: sponsors have a stake (feedback), signs are local (N04 other population), read unreported count against data_room_size.

## Plan (to be refined after a look at the table)
1. Describe the table: missingness rates by year, loss rate by year, deals per absence pattern.
2. Offline walk-forward harness (my own, for choosing what to send to the evaluator; scores reported only from `swarm eval`).
3. Experiments on dev via `swarm eval` (budget about 12).

## Look 1 at the table (explore1.py -> explore1.txt)
- 773 deals, 570 resolved, loss rate 0.314 overall, 0.307 on years 5-14. Yearly loss rate swings 0.162 to 0.476: large shared-year component.
- No-request flag (response_days NaN): 185 resolved, loss 0.227 vs 0.356 with a request. Same direction as N09.
- First-fund flag (quartile NaN): 144 resolved, loss 0.375 vs 0.293. OPPOSITE direction to N04 (0.7). N04 came from another population (field notes caution "signs are local").
- Unreported count U (rollover, growth, margin, concentration, tenure): U=0 0.312 (234), U=1 0.323 (279), U=2 0.265 (49), U=3 0.375 (8). No gradient in the raw table.
- Single flags: growth NaN 0.424 (33), tenure NaN 0.385 (65), rollover NaN 0.200 (35), margin NaN 0.217 (23), concentration NaN 0.302 (245). All small counts except concentration.
- Absence patterns: 46 distinct among resolved, only 5 with >= 50 deals -> pattern submodels (Mercaldo and Blume) not feasible; main-effect flags only.
- Absence rates by year: no-request share 0.21-0.46 without trend; first-fund share falls to 0.08 in years 17-19 (0.17-0.50 before); U mean 0.43-0.95.
- 106 sponsors; largest has 64 deals, most have under 15.

Decision on offline work: constitution rule 1 -> I do NOT compute Brier scores of candidates offline. Offline = coefficients, standard errors, likelihood-ratio statistics and permutation nulls on the public table (facts). Every candidate score comes from `swarm eval`; yearly Brier differences are taken from the evaluator's per-deal files.

## Look 2: in-sample logistic associations, 570 resolved (explore2.py -> explore2.txt)
Coefficients on the notes' own scales; "joint" = 29 cues + year dummies.
- f_noreq: univariate -0.632 (0.205); joint -0.558 (0.237). Note N09 -0.431. Holds.
- x_resp: univ +0.222 (0.116); joint +0.094 (0.147). Note N01 +0.405. Same sign, smaller.
- f_first: univ +0.368 (0.202); joint +0.290 (0.245). Note N04 -0.357. Sign opposite to the note.
- x_quart: univ +0.212 (0.095); joint +0.215 (0.112). Note N03 +0.263. Holds.
- x_synd: univ +0.380 (0.100); joint +0.406 (0.122). Note N02 +0.916 (64 deals). Real, less than half the note.
- x_lev: univ +0.246 (0.091); joint +0.147 (0.108). Note N05 +0.405. By sector group (year FE): sectors 1,4,6 +0.474 (0.167), other sectors +0.140 (0.120) -> effect sits in N05's own sample sectors.
- x_prem: univ +0.332 (0.094); joint +0.359 (0.111). Note N07 +0.336. Holds.
- x_roll: univ +0.035 (0.051). Note N08 -0.223. Not there.
- x_dtd: univ -0.232 (0.120); joint -0.032 (0.162). Note N10 -0.336 (unadjusted). Vanishes once other cues are in.
- x_d2f: univ -0.019 (0.247). Note N11 +0.470. Not visible (wide se).
- x_gp: univ -0.396 (0.107); joint -0.423 (0.124). Note N12 -0.799 (48 deals). Real, about half the note.
- Reporting flags: f_growth +0.740 (0.419), f_margin -0.811 (0.572), f_tenure +0.271 (0.308), f_roll -0.394 (0.486), f_conc +0.073 (0.211); count U -0.002 (0.137). Nothing clear; the count is flat.
- Other process cues: x_room -0.014 (0.106), x_deck -0.125 (0.119), x_site +0.126 (0.096), x_board +0.126 (0.156), x_auct +0.183 (0.146). Nothing clear.
- Reported values: x_growth -0.010 (0.120), x_margin +0.023 (0.127), x_conc +0.014 (0.118). Nothing.
- Sector loss rates 0.176 (business services) to 0.433 (software).
- log(multiple): mean 0.305, sd 0.704, skew 0.183 -> near normal; loss = log multiple < 0. A regression on log multiple may carry more information than the 0/1 outcome (to test).

## Look 3: carry-over checks and structure (explore3.py -> explore3.txt)
- Split-half (field note check "absence must mean the same later as before"), joint with year dummies:
  f_noreq years 0-7 -0.840 (0.313), years 8-14 -0.158 (0.312)  -> same sign, much weaker later (difference about 1.5 se). WATCH: possible fading.
  f_first +0.333 (0.305) / +0.242 (0.337) -> stable, positive in both halves, against N04.
  x_quart +0.164 (0.153) / +0.273 (0.146) stable. U +0.077 (0.198) / -0.015 (0.201) nothing.
  Reporting flags flip between halves (f_roll +0.085 -> -1.405; f_tenure -0.238 -> +0.652), 9 to 33 flagged deals per half: unusable. f_conc -0.012 / -0.049: nothing.
- Premium vs level: x_prem +0.385 (0.098) with x_smed +0.161 (0.066) beside it. Sector dummies on top of core 8: LR 13.10 on 7 df.
- Leverage: sectors 1,4,6 +0.409 (0.173); other sectors +0.025 (0.130) (N05's value is 0.405, its sample is those three sectors).
- After core 8 (f_noreq, x_resp, f_first, x_quart, x_synd, x_lev, x_prem, x_gp): x_dtd +0.011 (0.155), x_d2f +0.043 (0.273), x_roll +0.027 (0.057), U +0.060 (0.144), x_room -0.026 (0.101): nothing left. 111 resolved deals above 10% of fund, 29 above 15%.
- Log multiple, OLS with year dummies + core 8: residual sd 0.646, skew +0.248, excess kurtosis +1.780. t statistics: x_quart -3.87, x_synd -3.94, x_prem -4.01, x_gp +3.78, f_noreq +2.51, x_resp -1.66, x_lev -1.54, f_first -0.89. Same directions as the logistic fit, mostly sharper. Histogram is smooth through log multiple = 0 -> looks like a latent continuous outcome cut at 1.
- Sponsor persistence: shrunk past loss rate of the same sponsor, z between -0.49 and -0.11; overdispersion p = 0.273. No sponsor effect to learn.
- Year level: correlation of mean sector median multiple with yearly loss rate -0.200 (15 years). Nothing usable.

Working picture of the world: real cues = no-request flag, response time (weak), prior quartile, first-fund flag (sign against the note), syndicate breadth (half the note), leverage (N05's sectors only), entry premium, GP commitment (half the note). Not there: rollover, decision window after adjustment, deal-to-fund, reporting flags, unreported count, sponsor memory.

## Look 4: field-note checks part 2 (explore4.py -> explore4.txt)
- (a) Fading of the no-request flag? In log multiple (OLS, year dummies, core 8) the flag is +0.149 (0.120) / +0.160 (0.104) / +0.149 (0.101) in years 0-4 / 5-9 / 10-14: flat. Halves: +0.220 (0.088) vs +0.072 (0.086). Raw loss, no request vs request: 0.209 vs 0.388, 0.212 vs 0.362, 0.269 vs 0.317. Reading: no solid sign of fading; keep the flag, do not add forgetting.
- (b) Loss by response time: 1-2 days 0.200 (25), 3-4 0.338 (80), 5-6 0.326 (92), 7-9 0.370 (73), 10-14 0.446 (74), 15-24 0.414 (29), 25+ 0.250 (12); no request 0.227 (185). Mean log multiple falls +0.353 -> -0.049 from 1-2 to 15-24 days. Slope is real but below N01.
- (c) Sponsor usual level vs departure (field note 2 "how it would enter"): x_synd usual +0.458 (0.307) / departure +0.400 (0.123); f_noreq usual +0.040 (0.543) / departure -0.769 (0.254); x_gp usual -0.633 (0.305) / departure -0.317 (0.134). Usual and departure carry the same slope within error -> the raw cue is enough; the split costs a parameter per cue and loses 186 deals without two earlier offers. Not taken into the candidate.
- (d) Membership model, 14 absence/process cues, years 15-19 vs 0-14: c = 0.658; five random whole years: mean 0.593, 95th pct 0.630, share >= observed 0.005. Drivers: f_first -0.95 (0.24) (first-fund share 0.253 resolved vs 0.123 unresolved), x_site +0.23 (0.07), x_board -0.33 (0.13), f_noreq -0.40 (0.19) (0.325 vs 0.291). So the record HAS drifted, mostly in how many sponsors are first-time. The check says nothing about whether the flag's meaning moved.
- (e) Log multiple residuals (no year dummies): sd 0.650; standardised quantiles 1/5/25/50/75/95/99 = -2.49 -1.52 -0.57 0.01 0.46 1.64 2.91 (heavier tails than normal, right skew). Within-year sd 0.641, year component sd 0.114. Student t fit: df 4.48, scale 0.484.
- (f) Nested blocks with year dummies, LR and within-year shuffle null (300 shuffles): values alone 19.00 (null mean 4.16, 95th 10.77); process alone 33.28 (13.46, 22.26); process added to values 34.84 (13.55, 22.59); values added to process 20.56 (4.25, 11.06). All four at share 0.003. Both blocks carry signal the other does not have; in the process block it sits in f_noreq, x_synd, x_resp.

## Look 5: log multiple as the sharper instrument (explore5.py -> explore5.txt)
- After core 8 no extra cue reaches |t| 1.7 in log multiple: x_dtd +0.61, x_d2f -0.75, x_roll -0.91, U +0.52, f_roll +1.01, f_growth -0.76, f_margin +1.36, f_conc +0.49, f_tenure -0.69, x_room -0.65, x_deck +0.92, x_site -0.12, x_board -1.22, x_fee -1.64, x_smed -0.97.
- Sector dummies: F = 2.74 on (7, 540); business services +0.32 and consumer staples +0.38 above software. Candidate for a shrunken sector effect.
- Leverage by sector group in log multiple: sectors 1,4,6 -0.080 (0.045), others -0.028 (0.035), F for the split 2.25 on (2, 545); per-sector slopes do not line up with N05's three sectors (s6 -0.005, s2 -0.085, s5 -0.092). Keep one common leverage slope.
- Latent-outcome reading holds: inside winners the core slopes keep their signs (x_quart -0.097 (0.025), x_prem -0.063 (0.027), f_noreq +0.100 (0.054)); so the multiple carries information about the cues beyond the 0/1 loss.
- Quartile: loss 0.194 / 0.294 / 0.365 / 0.317 for quartiles 1-4, first fund 0.375 (mean log multiple +0.231, like quartiles 3-4). Breadth and GP commitment monotone.

## Design decisions so far (each written before the next step)
D1. Learn from `history` only, no `fit`: the dev score is then walk-forward, and on selection `history` contains the whole public table anyway.
D2. Two outcome models to compare on dev: (L) MAP logistic on loss; (M) ridge regression on log multiple, probability = smoothed empirical residual distribution below -fitted value, widened by coefficient uncertainty.
D3. Absence coding as in the field note: no-request flag + log2(days/6) filled 0; first-fund flag + (quartile - 2.5) filled 0; fills are constants, identical in every call.
D4. Priors: note values as centres, halved for the 64-deal and 48-deal notes (N02, N12), first-fund flag centred on 0 (N04 is another population and the table contradicts its sign), wide (sd 0.25 on the log-odds scale) so that 577+ outcomes dominate on selection. Dev scores of anything using these centres are optimistic: I chose them after seeing dev outcomes.
D5. Eval plan (about 12): incumbent; nested logistic blocks values / process / both (zero-centred) ; core with note centres as L and as M; then one change at a time on the better of L/M: + unreported count and reporting flags, + sector effect, robust loss, drift rule for the first-fund flag.

## Evaluations (dev = train split, walk-forward; all numbers from `swarm eval` replies / digest.py on the evaluator's series files)
- E000004 incumbent: score -0.217077 (se 0.015963), auc 0.4925.
- Field note 2 nested blocks, logistic MAP, zero-centred priors sd 0.25, base = incumbent:
  E000005 values (x_lev, x_prem, x_growth, x_margin): -0.215189; paired vs incumbent +0.001887 (year-clustered se 0.001718), 7/10 years ahead.
  E000006 process (f_noreq, x_resp, x_dtd, x_room, x_deck, x_site, x_synd, x_board, U): -0.214454; paired +0.002622 (se 0.004770), 6/10 years.
  E000007 both: -0.211988; paired +0.005089 (se 0.005031), 6/10 years; calibration slope 0.566.
  Reading: gains add up (0.0019 + 0.0026 ~ 0.0051), "both blocks together best" as in the source, but none clears one year-clustered se when the blocks have to be learned from 17 to ~370 outcomes with no outside centre.
- Core 8 cues with note centres (D4), sd 0.25:
  E000008 L-core (logistic): -0.198704; paired vs incumbent +0.018372 (se 0.011009, ratio +1.67), 6/10 years; auc 0.6697; calibration slope 0.803.
  E000009 M-core (log-multiple regression): -0.197582; paired +0.019494 (se 0.014225, ratio +1.37), 6/10 years; auc 0.6772; calibration slope 0.736.
  Reading: note centres carry the dev gain (compare E000007 at +0.0051 without centres). L and M are within 0.0011 of each other on dev, where priors dominate (17 to ~370 outcomes). Bad years for both: 12 (loss rate 0.179) and 5.
  Reliability tables of both look sane (bins 0.1-0.5 within a few points).

Next (one change at a time on M-core): no flags at all (fills only) / + unreported count and sponsor share / first-fund flag centred on N04 / drift rule / sector effect / robust loss / L+M mean.
- Field note 1 and 3 tests on M-core (each one change; paired numbers are vs E000009):
  E000010 no flags, fills only (x_resp filled 0 = six days, quartile filled 2.5): -0.199038; paired -0.001456 (se 0.002781, ratio -0.52), 5/10 years. Flags help by 0.0015, not separable from zero on dev.
  E000011 + unreported count U + sponsor running share: -0.197733; paired -0.000151 (se 0.000697); behaviour twin of M-core (corr 0.99881). The count does nothing.
  E000012 first-fund flag centred on N04 (-0.357) instead of 0: -0.198805; paired -0.001223 (se 0.000828, ratio -1.48), behind in 8/10 years. N04 as a centre costs.
  E000013 drift rule (shrink a flag's contribution when |z| of its yearly rate, resolved years vs later, exceeds 2): -0.197630; paired -0.000048 (se 0.000035); twin (corr 0.99999). The rule fires for the first-fund flag in 5 of 40 dev quarters (weights 0.53-0.91, drift_weights.txt) and at the first selection quarter (0.74). No measurable effect.
- More single changes on M-core (paired numbers vs E000009):
  E000014 + shrunken sector effect (8 dummies, prior sd 0.3 log-odds): -0.194743; paired +0.002839 (se 0.001158, ratio +2.45), 7/10 years; auc 0.6923; vs incumbent +0.022333 (se 0.014510, ratio +1.54), 7/10 years. KEEP.
  E000015 + Huber weights (1.5): -0.197393; paired +0.000189 (se 0.001514). No change -> not kept.
  E000016 mean of L and M: -0.197430; paired +0.000152 (se 0.001733). No change -> not kept.
- 13 dev evaluations used (E000004..E000016). Stop exploring.

## Finalist decision (written before the selection look)
M-core + sector effect (the E000014 configuration), rewritten as a clean standalone file with two safety changes that do not alter dev behaviour: a multiple of 0 counts as a (clipped) total loss instead of being dropped, and if fewer than 80% of resolved deals carry a multiple the same cues go through the logistic model. To be re-scored on dev once (must reproduce E000014) and then taken to selection with ONE look.
What it rests on: note centres for 8 cues; absence coded as flag + constant fill for the request and the previous fund (field note 1); log multiple as the outcome; shrunken sector effect.
Not carried from the field: unreported count / sponsor share (E000011), N04 as centre (E000012), drift rule (E000013), sponsor usual-level/departure split (explore4 (c)), pattern submodels (46 patterns, 5 with >= 50 deals).
- E000017 clean finalist file final_M_sector.py on dev: -0.194743 (se 0.008814), behaviour twin of E000014 (corr 1.0); offline check: max abs probability difference to c11 3.3e-16 over 577 public probabilities. Lint clean. Runtime 1.35 s.
  Reliability (dev): bins up to 0.6 within a few points except [0.3,0.4) 0.349 -> 0.250 (60) ; above 0.6: 0.653 -> 0.500 (14), 0.721 -> 0.500 (12), 0.837 -> 0.750 (4): too extreme at the top on dev. Calibration slope 0.778. Not corrected: no principled fix tested, and the note centres that drive early-dev extremes are outweighed by data on selection.
- State with the whole public table (final_state.txt): 570 resolved, residual scale 0.648, 12.3 effective parameters; log-odds-scale slopes f_noreq -0.460, x_resp +0.246, f_first +0.069, x_quart +0.312, x_synd +0.341, x_lev +0.125, x_prem +0.299, x_gp -0.364; sector effects from -0.406 (consumer staples) to +0.290 (software).
- Now: ONE selection look with final_M_sector.py.
- E000018 SELECTION look 1 of 2, final_M_sector.py (cand 665f6884c129): coarse score -0.1999631816 (bucket step 0.006665), incumbent on selection -0.2132940604, beats_incumbent_by_one_paired_se = true, health ok, 480 deals. The second look is NOT used: one finalist, no tuning against selection.

## Close of round 1, stage "ind" (seat I.10)
Posted: M000001 (finalist, selection E000018), M000002 nested blocks, M000003 block shuffle, M000004 split-half flags, M000005 patterns and count, M000006 notes audit, M000007 log multiple, M000008 logistic vs log multiple, M000009 flags vs fills, M000010 count (dead end), M000011 N04 centre (dead end), M000012 membership model, M000013 drift rule (dead end), M000014 sector effect, M000015 Huber / mean of models (dead end), M000016 sponsor usual-level split and sponsor memory (dead end).
Evaluations: 14 on dev (E000004..E000017), 1 on selection (E000018); second selection look unused. No job left running (explore4 and explore4f ran in the background and finished).

What I tried: the three methods of the field notes, each with its own carry-over check, then the candidate.
What survived from the field: absence coded as a flag beside a constant fill, for the information request and for the previous fund (worth about 0.0015 on dev, not separable from zero there; clear in the full table for the request flag). Process cues do carry signal beside reported values, but only three of them (request flag, breadth, response time).
What did not survive: the pooled count of unreported items and the sponsor's running share; single reporting flags; N04 as the centre of the first-fund flag; the drift rule; the sponsor usual-level/departure split; pattern submodels.
What the finalist owes to things outside the field: the research notes as prior centres (largest single step on dev), the five-year multiple as regression outcome, the sector effect.

What I could not check
- Whether the meaning of "no request" or "first fund" changes after year 19; the membership check sees rates only, and the rate of first-time sponsors has already halved in years 15-19.
- Whether the sector effect is real outside years 0-14: one F test (2.74 on 7 and 540) and one walk-forward difference (+0.002839, se 0.001158) on the same fifteen years, found among some 25 extra cues.
- Whether regressing log multiple beats logistic regression once 577+ outcomes are known: the dev split stops at about 370 known outcomes and shows no difference.
- The host's random-outcome control and the release test on a confirmation slice.
- Calibration at the top: on dev the 30 deals given 0.6 or more lost in about 53% of cases; I did not correct for it.
The assumption the conclusion leans on most: that the deals after year 19 are generated like those of years 0-14 (same cue slopes, same sector effects, loss still a cut of a multiple that the cues shift).

What I would do next: (1) a candidate with zero-centred priors and the same cues, to measure on selection-sized history how much the note centres still matter; (2) the sector effect with a fresh-data check; (3) a calibration check of the top bins on a second dev-like sample.

Code: final_M_sector.py (finalist), template.py + build.py + variants_extra.py (all scored variants c02..c13), feat.py + explore1..5.py + explore4f.py (public-table analyses), digest.py + ev.sh (evaluation digests), paired.txt (paired differences), mkmsgs.py + msgs/ (messages as posted).
